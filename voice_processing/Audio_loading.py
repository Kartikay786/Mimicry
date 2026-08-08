import os
import json
import time
from pathlib import Path
from typing import Dict, Union, Optional

import numpy as np
import torch
import torchaudio
import soundfile as sf


class AudioLoaderConfig:
    """Central config so behavior stays consistent across the pipeline."""

    TARGET_SAMPLE_RATE = 16000
    TARGET_CHANNELS = 1  # mono
    TARGET_DTYPE = torch.float32  # normalized float equivalent of 16-bit PCM
    SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".m4a", ".mp4"}

    # libsndfile (soundfile's backend) cannot decode m4a/aac containers, and
    # some older libsndfile builds don't have mp3 support either. These go
    # through the torchaudio fallback reader instead.
    FORMATS_REQUIRING_FALLBACK = {".m4a"}

    OUTPUT_DIR = Path("./loaded_audio")  # where load(save=True) writes output

    @staticmethod
    def get_device() -> torch.device:
        """
        Single point of control for CPU/GPU switching.
        Reads AUDIO_DEVICE env var: "cpu" | "cuda" | "cuda:0" | "auto" (default).
        """
        requested = os.environ.get("AUDIO_DEVICE", "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            # graceful fallback instead of crashing on machines without a GPU
            return torch.device("cpu")
        return torch.device(requested)


class AudioLoadError(RuntimeError):
    pass


class AudioLoader:
    """
    Loads an audio file and returns:
        {
            "waveform": torch.FloatTensor [num_samples]  (on target device),
            "sample_rate": 16000
        }
    """

    def __init__(self, config: AudioLoaderConfig = None):
        self.config = config or AudioLoaderConfig()
        self.device = self.config.get_device()
        # Cache resamplers by source sample rate — building one has real
        # overhead (FIR filter design) and files commonly repeat source SRs.
        self._resampler_cache: Dict[int, torchaudio.transforms.Resample] = {}

    def load(
        self,
        file_path: Union[str, Path],
        save: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Union[torch.Tensor, int, str]]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise AudioLoadError(f"Audio file not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in self.config.SUPPORTED_FORMATS:
            raise AudioLoadError(
                f"Unsupported format '{ext}'. Supported: {sorted(self.config.SUPPORTED_FORMATS)}"
            )

        waveform_np, source_sr = self._read_samples(file_path, ext)

        waveform = self._to_tensor(waveform_np)      # -> [channels, samples]
        waveform = self._to_mono(waveform)            # -> [1, samples]
        waveform = self._resample(waveform, source_sr)
        waveform = self._normalize_bit_depth(waveform)

        # Transfer to target device last: I/O + resample happen with cheap
        # CPU tensors, only the final (usually shorter, resampled) tensor
        # gets moved — this line is also the only thing that differs
        # between a CPU-only box and a GPU box, and it's driven by env var.
        waveform = waveform.to(self.device)

        result = {
            "waveform": waveform.squeeze(0).contiguous(),  # [num_samples]
            "sample_rate": self.config.TARGET_SAMPLE_RATE,
        }

        if save:
            result["saved_path"] = self._save(result, file_path, output_dir, filename)

        return result

    def _save(
        self,
        result: dict,
        source_path: Path,
        output_dir: Optional[Union[str, Path]],
        filename: Optional[str],
    ) -> str:
        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        stem = filename or f"{source_path.stem}_16k_mono_{int(time.time())}"
        wav_path = out_dir / f"{stem}.wav"
        meta_path = out_dir / f"{stem}.json"

        # move to CPU before writing — sf.write needs a numpy array
        waveform_cpu = result["waveform"].detach().to("cpu").numpy()
        sf.write(str(wav_path), waveform_cpu, result["sample_rate"], subtype="PCM_16")

        meta = {
            "source_file": str(source_path),
            "sample_rate": result["sample_rate"],
            "num_samples": int(waveform_cpu.shape[-1]),
            "duration_sec": round(waveform_cpu.shape[-1] / result["sample_rate"], 3),
            "audio_file": wav_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        print(f"[audio_loader] saved: {wav_path}")
        return str(wav_path)

    def _read_samples(self, file_path: Path, ext: str):
        """Returns (numpy waveform, source_sample_rate)."""
        if ext in self.config.FORMATS_REQUIRING_FALLBACK:
            return self._read_with_torchaudio(file_path)
        try:
            data, sr = sf.read(file_path, dtype="float32", always_2d=False)
            return data, sr
        except RuntimeError as e:
            # e.g. an mp3 the installed libsndfile build can't decode
            try:
                return self._read_with_torchaudio(file_path)
            except Exception:
                raise AudioLoadError(f"Failed to read '{file_path}': {e}") from e

    @staticmethod
    def _read_with_torchaudio(file_path: Path):
        waveform, sr = torchaudio.load(str(file_path))  # [channels, samples]
        return waveform.numpy().T, sr  # -> [samples, channels], matches soundfile's shape

    def _to_tensor(self, waveform_np: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(waveform_np)).to(self.config.TARGET_DTYPE)
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)  # [1, samples]
        else:
            tensor = tensor.T  # [samples, channels] -> [channels, samples]
        return tensor

    def _to_mono(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.shape[0] == self.config.TARGET_CHANNELS:
            return waveform
        return waveform.mean(dim=0, keepdim=True)

    def _resample(self, waveform: torch.Tensor, source_sr: int) -> torch.Tensor:
        target_sr = self.config.TARGET_SAMPLE_RATE
        if source_sr == target_sr:
            return waveform
        if source_sr not in self._resampler_cache:
            self._resampler_cache[source_sr] = torchaudio.transforms.Resample(
                orig_freq=source_sr, new_freq=target_sr
            )
        resampler = self._resampler_cache[source_sr].to(waveform.device)
        return resampler(waveform)

    def _normalize_bit_depth(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Clamp to [-1.0, 1.0] — the float equivalent dynamic range of 16-bit
        PCM — so downstream components can assume consistent scaling
        regardless of the source file's original bit depth.
        """
        return torch.clamp(waveform, -1.0, 1.0)


# ---- convenience functional API -------------------------------------------

_default_loader = AudioLoader()


def load_audio(file_path: Union[str, Path], **kwargs) -> Dict[str, Union[torch.Tensor, int, str]]:
    """Shared-instance convenience wrapper: load_audio("clip.wav", save=True)."""
    return _default_loader.load(file_path, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python audio_loader.py <path_to_audio_file>")
        sys.exit(1)

    result = load_audio(sys.argv[1], save=True)
    print(f"Device      : {_default_loader.device}")
    print(f"Sample rate : {result['sample_rate']}")
    print(f"Waveform    : shape={tuple(result['waveform'].shape)}, dtype={result['waveform'].dtype}")
    print(f"Saved to    : {result['saved_path']}")