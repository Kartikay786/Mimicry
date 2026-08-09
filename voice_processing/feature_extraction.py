import os
import json
from pathlib import Path
from typing import Dict, Union, Optional

import numpy as np
import torch
import torchaudio
import torchcrepe
from scipy.signal import find_peaks


class FeatureExtractionConfig:
    SAMPLE_RATE = 16000

    # shared frame config: 25ms window, 10ms hop @ 16kHz
    N_FFT = 400
    WIN_LENGTH = 400
    HOP_LENGTH = 160

    N_MELS = 80
    N_MFCC = 13

    CREPE_MODEL = "tiny"
    CREPE_FMIN = 50.0
    CREPE_FMAX = 550.0
    CREPE_BATCH_SIZE = 2048

    VOICED_CONFIDENCE_THRESHOLD = 0.5   # periodicity above this = voiced frame
    SILENCE_DB_BELOW_PEAK = 30.0        # frames this far below peak energy = pause

    OUTPUT_DIR = Path("./extracted_features")

    @staticmethod
    def get_device() -> torch.device:
        requested = os.environ.get("AUDIO_DEVICE", "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)


class FeatureExtractor:
    def __init__(self, config: FeatureExtractionConfig = None):
        self.config = config or FeatureExtractionConfig()
        self.device = self.config.get_device()

        self._mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.config.SAMPLE_RATE,
            n_fft=self.config.N_FFT,
            win_length=self.config.WIN_LENGTH,
            hop_length=self.config.HOP_LENGTH,
            n_mels=self.config.N_MELS,
            power=2.0,
        ).to(self.device)

        self._mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=self.config.SAMPLE_RATE,
            n_mfcc=self.config.N_MFCC,
            melkwargs={
                "n_fft": self.config.N_FFT,
                "win_length": self.config.WIN_LENGTH,
                "hop_length": self.config.HOP_LENGTH,
                "n_mels": self.config.N_MELS,
            },
        ).to(self.device)

    # ------------------------------------------------------------ features

    def _log_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = self._mel_transform(waveform)  # [n_mels, T]
        return torch.log(mel + 1e-6)

    def _mfcc(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._mfcc_transform(waveform)  # [n_mfcc, T]

    def _pitch(self, waveform: torch.Tensor):
        """Returns (pitch_hz [T], periodicity [T]) via CREPE tiny."""
        audio = waveform.unsqueeze(0) if waveform.dim() == 1 else waveform  # [1, samples]
        pitch, periodicity = torchcrepe.predict(
            audio,
            sample_rate=self.config.SAMPLE_RATE,
            hop_length=self.config.HOP_LENGTH,
            fmin=self.config.CREPE_FMIN,
            fmax=self.config.CREPE_FMAX,
            model=self.config.CREPE_MODEL,
            batch_size=self.config.CREPE_BATCH_SIZE,
            device=str(self.device),
            return_periodicity=True,
        )
        return pitch.squeeze(0), periodicity.squeeze(0)

    def _rms_energy(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Compute frame-wise RMS energy.

        Input:
            waveform: [T] or [1, T]

        Output:
            RMS energy: [num_frames]
        """
        signal = waveform.squeeze(0) if waveform.dim() > 1 else waveform
        signal = signal.contiguous()

        win_length = self.config.WIN_LENGTH
        hop_length = self.config.HOP_LENGTH
        pad = win_length // 2

        # Reflect padding requires at least a 2-D tensor.
        # Shape: [1, T]
        signal_2d = signal.unsqueeze(0)

        # Handle extremely short audio safely.
        if signal.numel() <= pad:
            # Reflect padding cannot be larger than the input dimension.
            # Fall back to constant padding for very short signals.
            padded = torch.nn.functional.pad(
                signal_2d,
                (pad, pad),
                mode="constant",
                value=0.0,
            )
        else:
            padded = torch.nn.functional.pad(
                signal_2d,
                (pad, pad),
                mode="reflect",
            )

        # [1, padded_T] -> [1, num_frames, win_length]
        frames = padded.unfold(
            dimension=-1,
            size=win_length,
            step=hop_length,
        )

        # Remove channel dimension.
        # [1, num_frames, win_length] -> [num_frames, win_length]
        frames = frames.squeeze(0)

        rms = torch.sqrt(
            torch.mean(frames ** 2, dim=-1) + 1e-12
        )

        return rms

    # ------------------------------------------------------------ prosody

    def _prosody(self, pitch: torch.Tensor, periodicity: torch.Tensor, energy: torch.Tensor, duration_sec: float) -> dict:
        n = min(pitch.shape[-1], periodicity.shape[-1], energy.shape[-1])
        pitch, periodicity, energy = pitch[:n], periodicity[:n], energy[:n]

        pitch_np = pitch.detach().cpu().numpy()
        periodicity_np = periodicity.detach().cpu().numpy()
        energy_np = energy.detach().cpu().numpy()

        voiced_mask = periodicity_np > self.config.VOICED_CONFIDENCE_THRESHOLD

        # -- pitch std (voiced frames only)
        voiced_pitch = pitch_np[voiced_mask]
        pitch_std = float(np.std(voiced_pitch)) if voiced_pitch.size > 1 else 0.0

        # -- pitch contour: voiced pitch with unvoiced gaps linearly interpolated
        pitch_contour = pitch_np.copy()
        if voiced_mask.any() and not voiced_mask.all():
            voiced_idx = np.flatnonzero(voiced_mask)
            pitch_contour = np.interp(np.arange(n), voiced_idx, pitch_np[voiced_idx])
        elif not voiced_mask.any():
            pitch_contour = np.zeros(n, dtype=np.float32)

        # -- pause ratio: frames far below peak energy (in dB) counted as pause
        energy_db = 20 * np.log10(energy_np + 1e-12)
        peak_db = energy_db.max()
        pause_mask = energy_db < (peak_db - self.config.SILENCE_DB_BELOW_PEAK)
        pause_ratio = float(np.mean(pause_mask))

        # -- energy variance
        energy_variance = float(np.var(energy_np))

        # -- speech rate: syllable-nuclei proxy via peak-picking on the
        # smoothed energy envelope (standard intensity-peak approach),
        # reported as peaks/sec.
        window = max(1, int(round(0.05 / (self.config.HOP_LENGTH / self.config.SAMPLE_RATE))))  # ~50ms smoothing
        kernel = np.ones(window) / window
        smoothed = np.convolve(energy_np, kernel, mode="same")
        min_distance = max(1, int(round(0.15 / (self.config.HOP_LENGTH / self.config.SAMPLE_RATE))))  # >=150ms apart
        height = smoothed.mean() + 0.25 * smoothed.std()
        peaks, _ = find_peaks(smoothed, height=height, distance=min_distance)
        speech_rate = float(len(peaks) / duration_sec) if duration_sec > 0 else 0.0

        return {
            "speech_rate": round(speech_rate, 3),          # syllable-like units/sec
            "pitch_std": round(pitch_std, 3),               # Hz
            "pause_ratio": round(pause_ratio, 3),            # 0..1
            "energy_variance": round(energy_variance, 6),
            "pitch_contour": pitch_contour.astype(np.float32),  # [T]
        }

    # ------------------------------------------------------------- public

    def extract(
        self,
        input_data: Dict[str, Union[torch.Tensor, int]],
        save: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Union[torch.Tensor, np.ndarray, dict, int]]:

        waveform = input_data["waveform"]
        sample_rate = input_data["sample_rate"]
        if sample_rate != self.config.SAMPLE_RATE:
            raise ValueError(
                f"Expected {self.config.SAMPLE_RATE}Hz input, got {sample_rate}Hz. "
                "Run this after the noise-removal stage."
            )

        if not isinstance(waveform, torch.Tensor):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
        waveform = waveform.to(self.device).to(torch.float32)
        duration_sec = waveform.shape[-1] / self.config.SAMPLE_RATE

        mel = self._log_mel_spectrogram(waveform)
        mfcc = self._mfcc(waveform)
        pitch, periodicity = self._pitch(waveform)
        energy = self._rms_energy(waveform)
        prosody = self._prosody(pitch, periodicity, energy, duration_sec)

        result = {
            "waveform": waveform.cpu().contiguous(),
            "mel_spectrogram": mel.cpu().contiguous(),
            "mfcc": mfcc.cpu().contiguous(),
            "pitch": pitch.cpu().contiguous(),
            "energy": energy.cpu().contiguous(),
            "prosody": prosody,
            "sample_rate": self.config.SAMPLE_RATE,
        }

        if save:
            result["saved_path"] = self._save(result, output_dir, filename)

        return result

    def _save(self, result: dict, output_dir, filename) -> str:
        import time

        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = filename or f"features_{int(time.time())}"
        npz_path = out_dir / f"{stem}.npz"
        meta_path = out_dir / f"{stem}.json"

        np.savez(
            npz_path,
            waveform=result["waveform"].numpy(),
            mel_spectrogram=result["mel_spectrogram"].numpy(),
            mfcc=result["mfcc"].numpy(),
            pitch=result["pitch"].numpy(),
            energy=result["energy"].numpy(),
            pitch_contour=result["prosody"]["pitch_contour"],
        )

        meta = {
            "sample_rate": result["sample_rate"],
            "prosody": {k: v for k, v in result["prosody"].items() if k != "pitch_contour"},
            "arrays_file": npz_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        print(f"[feature_extraction] saved: {npz_path}")
        return str(npz_path)


_default_extractor = FeatureExtractor()


def extract_features(input_data: Dict[str, Union[torch.Tensor, int]], **kwargs):
    """Convenience wrapper using a shared default extractor instance."""
    return _default_extractor.extract(input_data, **kwargs)


if __name__ == "__main__":
    import sys
    import soundfile as sf

    if len(sys.argv) < 2:
        print("Usage: python feature_extraction.py <path_to_16k_mono_wav>")
        sys.exit(1)

    audio, sr = sf.read(sys.argv[1], dtype="float32")
    waveform = torch.from_numpy(audio)

    output = extract_features({"waveform": waveform, "sample_rate": sr}, save=True)
    print(f"Device          : {_default_extractor.device}")
    print(f"Mel spectrogram : {tuple(output['mel_spectrogram'].shape)}")
    print(f"MFCC            : {tuple(output['mfcc'].shape)}")
    print(f"Pitch           : {tuple(output['pitch'].shape)}")
    print(f"Energy          : {tuple(output['energy'].shape)}")
    print(f"Prosody         : { {k: v for k, v in output['prosody'].items() if k != 'pitch_contour'} }")
    print(f"Saved to        : {output['saved_path']}")