"""
NOTE: Silero VAD and DeepFilterNet3 checkpoints are fetched via torch.hub /
pip cache on first run — requires internet once, then works fully offline.
"""

import json
import time
from pathlib import Path
from typing import Dict, Union, Optional

import numpy as np
import torch
import torchaudio
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # pipeline is CPU-only by design


class NoiseRemovalConfig:
    TARGET_SAMPLE_RATE = 16000
    TARGET_PEAK_DB = -1.0                 # normalization target
    DFN_SAMPLE_RATE = 48000               # DeepFilterNet3 operates at 48kHz

    VAD_THRESHOLD = 0.5
    VAD_MIN_SPEECH_MS = 300
    VAD_MIN_SILENCE_MS = 150

    BANDPASS_LOW_HZ = 80
    BANDPASS_HIGH_HZ = 7600
    BANDPASS_ORDER = 4

    QUALITY_REJECT_BELOW_DB = 15.0
    QUALITY_ACCEPT_ABOVE_DB = 20.0

    OUTPUT_DIR = Path("./processed_audio")


class NoiseRemovalPipeline:
    """
    Lazily loads heavy models once (Silero VAD, DeepFilterNet3) and reuses
    them across calls to process().
    """

    def __init__(self, config: NoiseRemovalConfig = None):
        self.config = config or NoiseRemovalConfig()
        self._vad_model = None
        self._vad_utils = None
        self._dfn_model = None
        self._dfn_state = None

    # ---------------------------------------------------------- model init

    def _load_vad(self):
        if self._vad_model is None:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False
            )
            self._vad_model = model
            self._vad_utils = utils  # (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks)
        return self._vad_model, self._vad_utils

    def _load_dfn(self):
        if self._dfn_model is None:
            from df.enhance import init_df
            model, df_state, _ = init_df()  # loads pretrained DeepFilterNet3
            self._dfn_model = model
            self._dfn_state = df_state
        return self._dfn_model, self._dfn_state

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _to_mono(waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            return waveform.unsqueeze(0)
        if waveform.shape[0] == 1:
            return waveform
        return waveform.mean(dim=0, keepdim=True)

    @staticmethod
    def _resample(waveform: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
        if src_sr == dst_sr:
            return waveform
        return torchaudio.functional.resample(waveform, src_sr, dst_sr)

    def _normalize_peak(self, waveform: torch.Tensor) -> torch.Tensor:
        peak = waveform.abs().max()
        if peak < 1e-8:
            return waveform  # silent clip, nothing to normalize
        target_linear = 10 ** (self.config.TARGET_PEAK_DB / 20.0)
        return waveform * (target_linear / peak)

    def _vad_trim(self, waveform: torch.Tensor):
        """Returns (speech_only_waveform, speech_timestamps in samples)."""
        model, utils = self._load_vad()
        get_speech_timestamps, _, _, _, collect_chunks = utils

        mono_1d = waveform.squeeze(0)
        timestamps = get_speech_timestamps(
            mono_1d,
            model,
            sampling_rate=self.config.TARGET_SAMPLE_RATE,
            threshold=self.config.VAD_THRESHOLD,
            min_speech_duration_ms=self.config.VAD_MIN_SPEECH_MS,
            min_silence_duration_ms=self.config.VAD_MIN_SILENCE_MS,
        )

        if not timestamps:
            # no speech detected — return as-is, downstream quality gate will reject
            return waveform, timestamps

        speech_only = collect_chunks(timestamps, mono_1d)
        return speech_only.unsqueeze(0), timestamps

    def _denoise_dfn(self, waveform: torch.Tensor) -> torch.Tensor:
        from df.enhance import enhance

        model, df_state = self._load_dfn()
        dfn_sr = df_state.sr()  # normally 48000

        audio_48k = self._resample(waveform, self.config.TARGET_SAMPLE_RATE, dfn_sr)
        enhanced_48k = enhance(model, df_state, audio_48k)
        return self._resample(enhanced_48k, dfn_sr, self.config.TARGET_SAMPLE_RATE)

    def _remove_echo(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Single-channel dereverberation/echo suppression via WPE
        (Weighted Prediction Error). No far-end reference signal is
        available here, so this targets late reverberation/echo tails
        rather than true acoustic echo cancellation.
        """
        try:
            from nara_wpe.wpe import wpe
            from nara_wpe.utils import stft, istft
        except ImportError:
            # graceful degrade: skip rather than break the pipeline
            print("[noise_removal] nara_wpe not installed, skipping echo removal")
            return waveform

        signal = waveform.squeeze(0).numpy().astype(np.float64)
        stft_options = dict(size=512, shift=128)

        Y = stft(signal[None, :], **stft_options).transpose(2, 0, 1)  # (F, D, T)
        Z = wpe(Y, taps=10, delay=3, iterations=3).transpose(1, 2, 0)  # back to (D, F, T)
        z = istft(Z, size=stft_options["size"], shift=stft_options["shift"])[0]

        z = z[: signal.shape[0]] if len(z) >= signal.shape[0] else np.pad(z, (0, signal.shape[0] - len(z)))
        return torch.from_numpy(z.astype(np.float32)).unsqueeze(0)

    def _bandpass_filter(self, waveform: torch.Tensor) -> torch.Tensor:
        nyquist = self.config.TARGET_SAMPLE_RATE / 2
        low = self.config.BANDPASS_LOW_HZ / nyquist
        high = self.config.BANDPASS_HIGH_HZ / nyquist
        sos = butter(self.config.BANDPASS_ORDER, [low, high], btype="band", output="sos")

        signal = waveform.squeeze(0).numpy()
        filtered = sosfiltfilt(sos, signal)
        return torch.from_numpy(filtered.astype(np.float32)).unsqueeze(0)

    @staticmethod
    def _estimate_quality_db(waveform: torch.Tensor, frame_ms: float = 20.0, sr: int = 16000) -> float:
        """
        Blind SNR-style quality estimate: frame the signal, treat the
        lowest-energy 10th percentile of frames as the noise floor and the
        top 90th percentile as speech, and compute the ratio in dB.
        (For perceptual quality metrics like PESQ/DNSMOS you'd need a
        reference signal or a dedicated MOS model — this is a practical
        reference-free proxy for the accept/reject gate.)
        """
        signal = waveform.squeeze(0).numpy()
        frame_len = int(sr * frame_ms / 1000)
        if len(signal) < frame_len:
            return 0.0

        n_frames = len(signal) // frame_len
        frames = signal[: n_frames * frame_len].reshape(n_frames, frame_len)
        energies = np.mean(frames ** 2, axis=1)
        energies = energies[energies > 0]
        if len(energies) < 2:
            return 0.0

        noise_floor = np.percentile(energies, 10)
        signal_level = np.percentile(energies, 90)
        if noise_floor < 1e-12:
            noise_floor = 1e-12

        return float(10 * np.log10(signal_level / noise_floor))

    # ------------------------------------------------------------- public

    def process(
        self,
        input_data: Dict[str, Union[torch.Tensor, int]],
        save: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Union[torch.Tensor, int, float, bool]]:

        waveform = input_data["waveform"]
        source_sr = input_data["sample_rate"]

        if not isinstance(waveform, torch.Tensor):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
        waveform = waveform.to(torch.float32)

        waveform = self._to_mono(waveform)
        waveform = self._resample(waveform, source_sr, self.config.TARGET_SAMPLE_RATE)
        waveform = self._normalize_peak(waveform)

        waveform, _ = self._vad_trim(waveform)
        waveform = self._denoise_dfn(waveform)
        waveform = self._remove_echo(waveform)
        waveform = self._bandpass_filter(waveform)
        waveform = torch.clamp(waveform, -1.0, 1.0)

        duration = waveform.shape[-1] / self.config.TARGET_SAMPLE_RATE
        quality_db = self._estimate_quality_db(waveform, sr=self.config.TARGET_SAMPLE_RATE)
        accepted = quality_db >= self.config.QUALITY_REJECT_BELOW_DB

        result = {
            "waveform": waveform.squeeze(0).contiguous(),
            "sample_rate": self.config.TARGET_SAMPLE_RATE,
            "duration": round(duration, 2),
            "quality_score_db": round(quality_db, 2),
            "accepted": accepted,
        }

        if save:
            result["saved_path"] = self._save(result, output_dir, filename)

        return result

    def _save(self, result: dict, output_dir, filename) -> str:
        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = filename or f"clean_{int(time.time())}"
        wav_path = out_dir / f"{stem}.wav"
        meta_path = out_dir / f"{stem}.json"

        sf.write(str(wav_path), result["waveform"].numpy(), result["sample_rate"], subtype="PCM_16")

        meta = {
            "sample_rate": result["sample_rate"],
            "duration": result["duration"],
            "quality_score_db": result["quality_score_db"],
            "accepted": result["accepted"],
            "audio_file": wav_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        print(f"[noise_removal] saved: {wav_path}  (quality={result['quality_score_db']} dB, "
              f"accepted={result['accepted']})")
        return str(wav_path)


_default_pipeline = NoiseRemovalPipeline()


def clean_audio(input_data: Dict[str, Union[torch.Tensor, int]], **kwargs):
    """Convenience wrapper using a shared default pipeline instance."""
    return _default_pipeline.process(input_data, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python noise_removal.py <path_to_audio_file>")
        sys.exit(1)

    raw, sr = sf.read(sys.argv[1], dtype="float32")
    raw_tensor = torch.from_numpy(raw.T if raw.ndim > 1 else raw)

    output = clean_audio({"waveform": raw_tensor, "sample_rate": sr})
    print(f"Duration     : {output['duration']}s")
    print(f"Quality (dB) : {output['quality_score_db']}")
    print(f"Accepted     : {output['accepted']}")