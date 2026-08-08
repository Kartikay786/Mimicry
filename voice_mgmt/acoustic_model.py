"""
acoustic_model_xtts_v2.py

Acoustic Model - real XTTS v2, wired as close to your spec as the actual
model genuinely allows.

WHAT MAPS AND WHAT DOESN'T:

- speaker_embedding: REAL. XTTS v2 has its own speaker encoder internally.
  `get_conditioning_latents(reference_wav)` runs it and returns
  (gpt_cond_latent, speaker_embedding) — this speaker_embedding is a real,
  usable, pretrained representation. It is NOT the same embedding your
  speaker_encoder.py (ECAPA-TDNN) produces, and you can't substitute one
  for the other — XTTS's GPT and HiFiGAN decoder were trained against ITS
  speaker encoder's output specifically, not against ECAPA. So this file
  takes a reference audio clip as input, not your speaker_embedding tensor.

- text_embedding: NOT REAL as an external input. XTTS tokenizes and embeds
  raw text internally (its own BPE tokenizer -> GPT token embeddings).
  There's no supported way to hand it a precomputed embedding from mT5 or
  anything else instead of text. So this file takes a raw text string.

- mel_spectrogram: partially real. `inference()` in recent Coqui TTS
  versions returns the generated waveform directly (it decodes through
  HiFiGAN internally); the intermediate mel/GPT-codes aren't a stable
  public output across versions. This wrapper exposes the waveform as the
  primary output and includes the raw XTTS speaker_embedding/gpt_cond_latent
  tensors for inspection, since those ARE the closest real analogues to
  your spec's inputs.

VERSION SENSITIVITY: `tts.synthesizer.tts_model` and the exact
`get_conditioning_latents`/`inference` signatures are internal to the
Coqui TTS library and have changed across versions. This was written
against TTS>=0.22. If an attribute is missing, run
`pip show TTS` and check Coqui's XTTS usage docs for your installed
version — don't assume the path below is stable long-term.

pip install TTS
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from TTS.api import TTS


class XTTSAcousticModel:
    def __init__(self, device: str = "cuda", model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"):
        self.device = device
        self._tts = TTS(model_name).to(device)
        self._model = self._tts.synthesizer.tts_model  # underlying Xtts instance

    def get_speaker_conditioning(self, reference_wav_paths: Union[str, List[str]]):
        """Runs XTTS's own speaker encoder on reference audio. This is the
        real analogue of your spec's 'speaker_embedding' input."""
        if isinstance(reference_wav_paths, str):
            reference_wav_paths = [reference_wav_paths]
        gpt_cond_latent, speaker_embedding = self._model.get_conditioning_latents(
            audio_path=reference_wav_paths
        )
        return gpt_cond_latent, speaker_embedding

    def generate(
        self,
        text: str,
        reference_wav_paths: Union[str, List[str]],
        language: str = "en",
        gpt_cond_latent: Optional[torch.Tensor] = None,
        speaker_embedding: Optional[torch.Tensor] = None,
        save_path: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        text: raw text (XTTS embeds this internally — no external
              text_embedding input exists in the real model).
        reference_wav_paths: path(s) to a short clean clip of the target
              speaker's voice — used to derive XTTS's own speaker
              conditioning if gpt_cond_latent/speaker_embedding aren't
              passed in directly.
        gpt_cond_latent, speaker_embedding: pass these in to skip
              re-encoding the reference audio (e.g. cache from a previous
              call for the same speaker).
        """
        if gpt_cond_latent is None or speaker_embedding is None:
            gpt_cond_latent, speaker_embedding = self.get_speaker_conditioning(reference_wav_paths)

        output = self._model.inference(
            text,
            language,
            gpt_cond_latent,
            speaker_embedding,
        )
        waveform = torch.as_tensor(output["wav"])

        result = {
            "waveform": waveform,
            "speaker_embedding": speaker_embedding,   # XTTS's own, not your ECAPA embedding
            "gpt_cond_latent": gpt_cond_latent,
            "sample_rate": 24000,  # XTTS v2 default output rate
        }

        if save_path:
            import soundfile as sf
            sf.write(save_path, waveform.numpy(), result["sample_rate"])
            result["saved_path"] = save_path
            print(f"[acoustic_model_xtts_v2] saved: {save_path}")

        return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('Usage: python acoustic_model_xtts_v2.py "text to speak" reference_speaker.wav')
        sys.exit(1)

    model = XTTSAcousticModel(device="cuda" if torch.cuda.is_available() else "cpu")
    result = model.generate(
        text=sys.argv[1],
        reference_wav_paths=sys.argv[2],
        save_path="xtts_output.wav",
    )
    print(f"Waveform shape         : {tuple(result['waveform'].shape)}")
    print(f"Speaker embedding shape: {tuple(result['speaker_embedding'].shape)}")
    print(f"GPT cond latent shape  : {tuple(result['gpt_cond_latent'].shape)}")