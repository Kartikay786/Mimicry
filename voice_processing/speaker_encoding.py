"""
speaker_encoder.py

Speaker Encoder Component - Voice Processing Pipeline
------------------------------------------------------
Extracts a speaker embedding from a cleaned waveform using a pretrained
ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb), plus a lightweight
"speaker profile" of heuristic attributes.

IMPORTANT — read before treating this as production-ready:

1. DIMENSION MISMATCH IN THE SPEC: the spec's model line says
   "ECAPA-TDNN (Embedding: 256)" but the output block says "dimension": 512.
   The actual pretrained speechbrain ECAPA-TDNN outputs 192-dim embeddings
   natively. I did not silently pick one — OUTPUT_EMBEDDING_DIM below is
   the single place to set it (256, 512, or anything else); a Linear layer
   projects 192 -> OUTPUT_EMBEDDING_DIM. That Linear layer is RANDOMLY
   INITIALIZED (no training data was given). Using it as-is will scramble
   the speaker-discriminative structure of the embedding — it only fixes
   the output *shape*, not embedding quality. For a real product you must
   either (a) fine-tune this projection on labeled speaker data, or
   (b) skip it and use the native 192-dim embedding directly (recommended
   until you have training data — see `raw_embedding_192` in the result).

2. "DNN / Pooling / Embedding Projection" in the spec describe ECAPA-TDNN's
   OWN internal architecture (TDNN blocks -> Attentive Statistics Pooling ->
   embedding layer) — that's what the pretrained model already does per
   audio chunk. This module's own job on top of that is: validate ->
   chunk -> embed each chunk -> combine chunks (mean of L2-normalized
   per-chunk embeddings, the standard approach for long-audio speaker
   verification) -> project -> L2 normalize -> quality estimate.

3. "estimated_gender", "accent", and parts of "voice_quality" in the spec's
   speaker_profile require dedicated trained classifiers we don't have
   here. Gender is a crude pitch-threshold heuristic (label it as such to
   users — it is unreliable, especially outside typical adult pitch
   ranges). Accent is NOT estimated — no accent classifier is integrated,
   so it's reported as "Unknown" rather than inventing a label + confidence
   number. Plug in a real classifier for both if you need them for real.

4. Input schema gap: the spec's input for this stage has no "sample_rate"
   key. This module assumes 16000 Hz (guaranteed by the earlier pipeline
   stages) and validates against it only if the caller supplies one.
   "mel_spectrogram" is accepted for interface compatibility but not
   used — the pretrained ECAPA model computes its own internal features
   from the raw waveform.

DEVICE SWITCHING (CPU <-> GPU): same AUDIO_DEVICE env var convention as the
rest of the pipeline.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from scipy.signal import find_peaks


class SpeakerEncoderConfig:
    SAMPLE_RATE = 16000

    CHUNK_SEC = 5.0
    OVERLAP_SEC = 2.0
    HOP_SEC = CHUNK_SEC - OVERLAP_SEC  # 3.0s
    MIN_CHUNK_FRACTION = 0.5  # drop a trailing chunk shorter than 50% of CHUNK_SEC

    MIN_DURATION_SEC = 1.0
    SILENCE_RMS_THRESHOLD = 1e-4

    RAW_EMBEDDING_DIM = 192   # native speechbrain ECAPA-TDNN output
    OUTPUT_EMBEDDING_DIM = 256  # <- set to 512 here if you need the spec's output dim instead

    MIN_CHUNKS_FOR_HIGH_CONFIDENCE = 3

    VOICED_PITCH_MIN_HZ = 60.0
    VOICED_PITCH_MAX_HZ = 400.0
    GENDER_PITCH_THRESHOLD_HZ = 165.0  # crude heuristic split, NOT a trained classifier

    SPEECH_RATE_SLOW_MAX = 2.5   # syllable-proxy units/sec
    SPEECH_RATE_FAST_MIN = 4.5

    OUTPUT_DIR = Path("./speaker_embeddings")

    @staticmethod
    def get_device() -> torch.device:
        requested = os.environ.get("AUDIO_DEVICE", "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)


class AudioValidationError(RuntimeError):
    pass


class SpeakerEncoder:
    def __init__(self, config: SpeakerEncoderConfig = None, seed: int = 42):
        self.config = config or SpeakerEncoderConfig()
        self.device = self.config.get_device()
        self._ecapa_model = None  # lazy-loaded pretrained speechbrain model

        # Fixed seed so the projection is at least reproducible across runs
        # — it is still an UNTRAINED random projection (see module docstring).
        generator = torch.Generator().manual_seed(seed)
        self._projection = nn.Linear(self.config.RAW_EMBEDDING_DIM, self.config.OUTPUT_EMBEDDING_DIM)
        with torch.no_grad():
            self._projection.weight.copy_(
                torch.randn(self._projection.weight.shape, generator=generator) * 0.02
            )
            self._projection.bias.zero_()
        self._projection = self._projection.to(self.device).eval()

    # ------------------------------------------------------------ model

    def _load_ecapa(self):
        if self._ecapa_model is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:
                from speechbrain.pretrained import EncoderClassifier  # older speechbrain versions
            self._ecapa_model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": str(self.device)},
                savedir="./.pretrained_models/spkrec-ecapa-voxceleb",
            )
        return self._ecapa_model

    # -------------------------------------------------------- validation

    def _validate(self, waveform: torch.Tensor, sample_rate: Optional[int]):
        if waveform is None or waveform.numel() == 0:
            raise AudioValidationError("Empty waveform.")
        if torch.isnan(waveform).any() or torch.isinf(waveform).any():
            raise AudioValidationError("Corrupted waveform: contains NaN/Inf values.")
        if sample_rate is not None and sample_rate != self.config.SAMPLE_RATE:
            raise AudioValidationError(
                f"Expected {self.config.SAMPLE_RATE}Hz, got {sample_rate}Hz."
            )

        duration_sec = waveform.shape[-1] / self.config.SAMPLE_RATE
        if duration_sec < self.config.MIN_DURATION_SEC:
            raise AudioValidationError(
                f"Audio too short: {duration_sec:.2f}s < {self.config.MIN_DURATION_SEC}s minimum."
            )

        rms = torch.sqrt(torch.mean(waveform ** 2))
        if rms < self.config.SILENCE_RMS_THRESHOLD:
            raise AudioValidationError("Audio is silent (RMS below threshold).")

        return duration_sec

    # ------------------------------------------------------------ chunking

    def _chunk(self, waveform: torch.Tensor) -> List[torch.Tensor]:
        sr = self.config.SAMPLE_RATE
        chunk_len = int(self.config.CHUNK_SEC * sr)
        hop_len = int(self.config.HOP_SEC * sr)

        signal = waveform.squeeze(0) if waveform.dim() > 1 else waveform
        total_len = signal.shape[-1]

        if total_len <= chunk_len:
            pad_amount = chunk_len - total_len
            return [torch.nn.functional.pad(signal, (0, pad_amount))]

        chunks = []
        start = 0
        while start < total_len:
            end = start + chunk_len
            chunk = signal[start:end]
            if chunk.shape[-1] < chunk_len:
                if chunk.shape[-1] < chunk_len * self.config.MIN_CHUNK_FRACTION:
                    break  # trailing sliver too short to be useful, drop it
                chunk = torch.nn.functional.pad(chunk, (0, chunk_len - chunk.shape[-1]))
            chunks.append(chunk)
            if end >= total_len:
                break
            start += hop_len
        return chunks

    # ------------------------------------------------------------ embedding

    def _embed_chunks(self, chunks: List[torch.Tensor]) -> torch.Tensor:
        model = self._load_ecapa()
        batch = torch.stack(chunks).to(self.device)  # [num_chunks, samples]
        with torch.no_grad():
            embeddings = model.encode_batch(batch)  # [num_chunks, 1, 192]
        return embeddings.squeeze(1)  # [num_chunks, 192]

    @staticmethod
    def _combine_chunks(chunk_embeddings: torch.Tensor) -> torch.Tensor:
        """Mean of L2-normalized per-chunk embeddings — the standard way to
        fold multiple windows of the same speaker into one embedding."""
        normalized = torch.nn.functional.normalize(chunk_embeddings, p=2, dim=-1)
        return normalized.mean(dim=0)

    def _project_and_normalize(self, embedding: torch.Tensor):
        raw = embedding.clone()
        with torch.no_grad():
            projected = self._projection(embedding.to(self.device))
        projected = torch.nn.functional.normalize(projected, p=2, dim=-1)
        return projected.cpu(), torch.nn.functional.normalize(raw, p=2, dim=-1).cpu()

    # ------------------------------------------------------------ profile

    def _quick_pitch_track(self, waveform: torch.Tensor) -> np.ndarray:
        """Lightweight autocorrelation-based F0 (not CREPE — kept cheap since
        this is just for the descriptive profile, not the main features
        stage). Returns Hz values for voiced-ish frames only."""
        signal = waveform.squeeze(0) if waveform.dim() > 1 else waveform
        pitch = torchaudio.functional.detect_pitch_frequency(
            signal.unsqueeze(0), sample_rate=self.config.SAMPLE_RATE
        ).squeeze(0)
        pitch_np = pitch.cpu().numpy()
        voiced = pitch_np[
            (pitch_np >= self.config.VOICED_PITCH_MIN_HZ) & (pitch_np <= self.config.VOICED_PITCH_MAX_HZ)
        ]
        return voiced

    def _estimate_speaking_rate_label(self, waveform: torch.Tensor, duration_sec: float) -> str:
        signal = (waveform.squeeze(0) if waveform.dim() > 1 else waveform).cpu().numpy()
        frame_len, hop_len = 400, 160  # 25ms/10ms @ 16kHz, matches feature-extraction stage
        n_frames = max(1, (len(signal) - frame_len) // hop_len + 1)
        energies = np.array([
            np.sqrt(np.mean(signal[i * hop_len: i * hop_len + frame_len] ** 2) + 1e-12)
            for i in range(n_frames)
        ])
        if len(energies) < 3:
            return "Unknown"

        smoothed = np.convolve(energies, np.ones(5) / 5, mode="same")
        peaks, _ = find_peaks(smoothed, height=smoothed.mean() + 0.25 * smoothed.std(), distance=15)
        rate = len(peaks) / duration_sec if duration_sec > 0 else 0.0

        if rate < self.config.SPEECH_RATE_SLOW_MAX:
            return "Slow"
        if rate > self.config.SPEECH_RATE_FAST_MIN:
            return "Fast"
        return "Normal"

    def _estimate_signal_quality(self, waveform: torch.Tensor) -> float:
        """0..1 proxy from clipping + dynamic range. Not a perceptual model."""
        signal = (waveform.squeeze(0) if waveform.dim() > 1 else waveform).cpu().numpy()
        clipping_ratio = float(np.mean(np.abs(signal) > 0.98))
        dynamic_range = float(np.percentile(np.abs(signal), 95) - np.percentile(np.abs(signal), 5))
        score = (1.0 - clipping_ratio) * min(dynamic_range / 0.3, 1.0)
        return float(np.clip(score, 0.0, 1.0))

    def _build_speaker_profile(self, waveform: torch.Tensor, duration_sec: float) -> dict:
        voiced_pitch = self._quick_pitch_track(waveform)

        if voiced_pitch.size > 0:
            mean_pitch = float(np.mean(voiced_pitch))
            pitch_range = [int(np.percentile(voiced_pitch, 10)), int(np.percentile(voiced_pitch, 90))]
            estimated_gender = "Male" if mean_pitch < self.config.GENDER_PITCH_THRESHOLD_HZ else "Female"
        else:
            pitch_range = [0, 0]
            estimated_gender = "Unknown"

        signal_quality = self._estimate_signal_quality(waveform)
        voice_quality = "Clear" if signal_quality > 0.8 else ("Moderate" if signal_quality > 0.5 else "Degraded")

        return {
            "estimated_gender": estimated_gender,  # heuristic (pitch threshold), not a trained classifier
            "estimated_pitch_range": pitch_range,   # Hz, 10th-90th percentile of voiced frames
            "speaking_rate": self._estimate_speaking_rate_label(waveform, duration_sec),
            "accent": "Unknown (no accent classifier integrated)",
            "voice_quality": voice_quality,         # heuristic from clipping/dynamic range
        }

    def _estimate_confidence(self, chunk_embeddings: torch.Tensor, waveform: torch.Tensor) -> float:
        num_chunks = chunk_embeddings.shape[0]
        if num_chunks > 1:
            normalized = torch.nn.functional.normalize(chunk_embeddings, p=2, dim=-1)
            sim_matrix = normalized @ normalized.T
            mask = ~torch.eye(num_chunks, dtype=torch.bool)
            consistency = float(sim_matrix[mask].mean())
        else:
            consistency = 0.7  # single chunk: no cross-chunk evidence either way

        duration_factor = min(num_chunks / self.config.MIN_CHUNKS_FOR_HIGH_CONFIDENCE, 1.0)
        signal_quality = self._estimate_signal_quality(waveform)

        confidence = 0.5 * consistency + 0.3 * duration_factor + 0.2 * signal_quality
        return float(np.clip(confidence, 0.0, 1.0))

    # ------------------------------------------------------------- public

    def encode(
        self,
        input_data: Dict[str, Union[torch.Tensor, int, None]],
        save: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> dict:
        waveform = input_data["waveform"]
        sample_rate = input_data.get("sample_rate")  # spec's input has no sample_rate key; see docstring

        if not isinstance(waveform, torch.Tensor):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
        waveform = waveform.to(torch.float32)

        duration_sec = self._validate(waveform, sample_rate)

        chunks = self._chunk(waveform)
        chunk_embeddings = self._embed_chunks(chunks)
        combined = self._combine_chunks(chunk_embeddings)
        projected, raw_normalized = self._project_and_normalize(combined)

        profile = self._build_speaker_profile(waveform, duration_sec)
        confidence = self._estimate_confidence(chunk_embeddings, waveform)

        result = {
            "speaker_embedding": projected.tolist(),
            "dimension": self.config.OUTPUT_EMBEDDING_DIM,
            "raw_embedding_192": raw_normalized.tolist(),  # native, untouched by the random projection
            "speaker_profile": profile,
            "confidence": round(confidence, 3),
            "num_chunks_used": len(chunks),
        }

        if save:
            result["saved_path"] = self._save(result, output_dir, filename)

        return result

    def _save(self, result: dict, output_dir, filename) -> str:
        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = filename or f"speaker_{int(time.time())}"
        path = out_dir / f"{stem}.json"
        path.write_text(json.dumps(result, indent=2))
        print(f"[speaker_encoder] saved: {path}")
        return str(path)


_default_encoder = SpeakerEncoder()


def encode_speaker(input_data: Dict[str, Union[torch.Tensor, int]], **kwargs):
    """Convenience wrapper using a shared default encoder instance."""
    return _default_encoder.encode(input_data, **kwargs)


if __name__ == "__main__":
    import sys
    import soundfile as sf

    if len(sys.argv) < 2:
        print("Usage: python speaker_encoder.py <path_to_16k_mono_wav>")
        sys.exit(1)

    audio, sr = sf.read(sys.argv[1], dtype="float32")
    waveform = torch.from_numpy(audio)

    output = encode_speaker({"waveform": waveform, "sample_rate": sr}, save=True)
    print(f"Device       : {_default_encoder.device}")
    print(f"Dimension    : {output['dimension']}")
    print(f"Confidence   : {output['confidence']}")
    print(f"Chunks used  : {output['num_chunks_used']}")
    print(f"Profile      : {output['speaker_profile']}")
    print(f"Saved to     : {output['saved_path']}")