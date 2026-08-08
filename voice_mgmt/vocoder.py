"""
vocoder.py

Vocoder Component - Voice Processing Pipeline
------------------------------------------------------
Mel-spectrogram -> waveform -> PCM samples -> saved audio file.

Uses a real pretrained HiFiGAN (speechbrain/tts-hifigan-ljspeech, 22050Hz),
matching your spec's output sample rate exactly.

CRITICAL COMPATIBILITY NOTE — read this before feeding it a mel from
elsewhere in your pipeline:

This HiFiGAN was trained on mel-spectrograms with this EXACT format:
    sample_rate=22050, n_fft=1024, hop_length=256, win_length=1024,
    n_mels=80, f_min=0, f_max=8000, power=1, mel_scale="slaney",
    norm="slaney", compression=True

Your feature_extraction.py stage produces a DIFFERENT mel (16kHz,
hop_length=160, n_fft=400) — that one is tuned for prosody/pitch/MFCC
analysis, not for feeding this vocoder. Your acoustic_model.py's output
mel also won't match unless you specifically train it to. Mismatched mel
format doesn't error out — it just produces garbled or wrong-speed audio,
which is worse than a crash because it looks like it's working.

Use `compute_compatible_mel()` below to get a mel in the right format from
a raw waveform, or make sure whatever produces your mel upstream uses
these exact parameters.

DEVICE SWITCHING (CPU <-> GPU): same AUDIO_DEVICE env var convention as
the rest of the pipeline.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
import soundfile as sf


class VocoderConfig:
    SAMPLE_RATE = 22050
    N_FFT = 1024
    HOP_LENGTH = 256
    WIN_LENGTH = 1024
    N_MELS = 80
    F_MIN = 0.0
    F_MAX = 8000.0

    OUTPUT_DIR = Path("./generated_audio")

    @staticmethod
    def get_device() -> torch.device:
        requested = os.environ.get("AUDIO_DEVICE", "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)


def compute_compatible_mel(waveform: torch.Tensor, sample_rate: int, config: VocoderConfig = None) -> torch.Tensor:
    """Computes a mel-spectrogram in the exact format this vocoder expects.
    Use this rather than reusing feature_extraction.py's mel, which is
    tuned for analysis (16kHz), not for this 22050Hz vocoder."""
    from speechbrain.lobes.models.HifiGAN import mel_spectogram

    config = config or VocoderConfig()
    signal = waveform.squeeze(0) if waveform.dim() > 1 else waveform

    if sample_rate != config.SAMPLE_RATE:
        import torchaudio
        signal = torchaudio.functional.resample(signal, sample_rate, config.SAMPLE_RATE)

    mel, _ = mel_spectogram(
        sample_rate=config.SAMPLE_RATE,
        hop_length=config.HOP_LENGTH,
        win_length=config.WIN_LENGTH,
        n_fft=config.N_FFT,
        n_mels=config.N_MELS,
        f_min=config.F_MIN,
        f_max=config.F_MAX,
        power=1,
        normalized=False,
        min_max_energy_norm=True,
        norm="slaney",
        mel_scale="slaney",
        compression=True,
        audio=signal,
    )
    return mel  # [n_mels, T]


class HiFiGANVocoder:
    def __init__(self, config: VocoderConfig = None):
        self.config = config or VocoderConfig()
        self.device = self.config.get_device()
        self._model = None

    def _load(self):
        if self._model is None:
            from speechbrain.inference.vocoders import HIFIGAN
            self._model = HIFIGAN.from_hparams(
                source="speechbrain/tts-hifigan-ljspeech",
                savedir="./.pretrained_models/tts-hifigan-ljspeech",
                run_opts={"device": str(self.device)},
            )
        return self._model

    def synthesize(
        self,
        input_data: Dict[str, Union[torch.Tensor, np.ndarray]],
        save: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Union[torch.Tensor, int, str]]:

        mel = input_data["mel_spectrogram"]
        if not isinstance(mel, torch.Tensor):
            mel = torch.as_tensor(mel, dtype=torch.float32)
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)  # [1, n_mels, T] — decode_batch expects a batch dim

        if mel.shape[1] != self.config.N_MELS:
            raise ValueError(
                f"Expected mel with {self.config.N_MELS} mel bands, got {mel.shape[1]}. "
                "This is almost certainly a mismatched mel format — see module docstring."
            )

        model = self._load()
        with torch.no_grad():
            waveform = model.decode_batch(mel.to(self.device))  # -> waveform

        waveform = waveform.squeeze().cpu()  # [samples]

        # peak-normalize to avoid clipping distortion before quantizing to PCM
        peak = waveform.abs().max()
        if peak > 1.0:
            waveform = waveform / peak

        pcm_samples = self._to_pcm16(waveform)

        result = {
            "waveform": waveform,
            "pcm_samples": pcm_samples,
            "sample_rate": self.config.SAMPLE_RATE,
        }

        if save:
            result["saved_path"] = self._save(pcm_samples, output_dir, filename)

        return result

    @staticmethod
    def _to_pcm16(waveform: torch.Tensor) -> np.ndarray:
        """Float [-1, 1] waveform -> 16-bit PCM integer samples."""
        clipped = torch.clamp(waveform, -1.0, 1.0)
        return (clipped.numpy() * 32767.0).astype(np.int16)

    def _save(self, pcm_samples: np.ndarray, output_dir, filename) -> str:
        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = filename or f"generated_{int(time.time())}"
        wav_path = out_dir / f"{stem}.wav"
        meta_path = out_dir / f"{stem}.json"

        sf.write(str(wav_path), pcm_samples, self.config.SAMPLE_RATE, subtype="PCM_16")

        meta = {
            "sample_rate": self.config.SAMPLE_RATE,
            "num_samples": int(len(pcm_samples)),
            "duration_sec": round(len(pcm_samples) / self.config.SAMPLE_RATE, 3),
            "audio_file": wav_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        print(f"[vocoder] saved: {wav_path}")
        return str(wav_path)


_default_vocoder = HiFiGANVocoder()


def synthesize_audio(input_data: Dict[str, Union[torch.Tensor, np.ndarray]], **kwargs):
    """Convenience wrapper using a shared default vocoder instance."""
    return _default_vocoder.synthesize(input_data, **kwargs)


if __name__ == "__main__":
    # Structural demo: build a mel from a wav using the CORRECT format for
    # this vocoder, then vocode it back — a useful sanity check that the
    # mel<->vocoder pairing round-trips cleanly.
    import sys

    if len(sys.argv) < 2:
        print("Usage: python vocoder.py <path_to_wav_file>")
        sys.exit(1)

    audio, sr = sf.read(sys.argv[1], dtype="float32")
    waveform = torch.from_numpy(audio)

    mel = compute_compatible_mel(waveform, sr)
    result = synthesize_audio({"mel_spectrogram": mel}, filename="vocoder_roundtrip")

    print(f"Device       : {_default_vocoder.device}")
    print(f"Sample rate  : {result['sample_rate']}")
    print(f"Waveform     : shape={tuple(result['waveform'].shape)}")
    print(f"Saved to     : {result['saved_path']}")