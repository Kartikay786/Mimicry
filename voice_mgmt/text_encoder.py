import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from transformers import AutoTokenizer, MT5EncoderModel


class TextEncoderConfig:
    # "google/mt5-small" (512-dim) is the practical default. Larger variants
    # (mt5-base=768, mt5-large=1024, mt5-xl=2048, mt5-xxl=4096) trade
    # compute/memory for quality — swap this string, nothing else changes.
    MODEL_NAME = "google/mt5-small"
    MAX_LENGTH = 512

    OUTPUT_DIR = Path("./text_embeddings")

    @staticmethod
    def get_device() -> torch.device:
        requested = os.environ.get("AUDIO_DEVICE", "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)


class TextEncoder:
    def __init__(self, config: TextEncoderConfig = None):
        self.config = config or TextEncoderConfig()
        self.device = self.config.get_device()
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.MODEL_NAME, legacy=False)
            self._model = MT5EncoderModel.from_pretrained(self.config.MODEL_NAME).to(self.device).eval()
        return self._tokenizer, self._model

    def encode(
        self,
        text: Union[str, List[str]],
        save: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
    ) -> dict:
        tokenizer, model = self._load()
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]

        encoded = tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.MAX_LENGTH,
            padding=True,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_dim]

        # per-item sequence embedding, padding stripped using its own attention mask
        sequence_embeddings = []
        for i in range(hidden_states.shape[0]):
            valid_len = int(attention_mask[i].sum().item())
            sequence_embeddings.append(hidden_states[i, :valid_len, :].cpu())

        # masked mean pooling -> one fixed-size vector per item
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = pooled.cpu()

        tokens_per_item = [tokenizer.convert_ids_to_tokens(input_ids[i][: int(attention_mask[i].sum())])
                            for i in range(len(texts))]

        result = {
            "text_embedding": sequence_embeddings[0].tolist() if not is_batch else [e.tolist() for e in sequence_embeddings],
            "pooled_embedding": pooled[0].tolist() if not is_batch else pooled.tolist(),
            "sequence_length": len(tokens_per_item[0]) if not is_batch else [len(t) for t in tokens_per_item],
            "hidden_dim": hidden_states.shape[-1],
            "tokens": tokens_per_item[0] if not is_batch else tokens_per_item,
        }

        if save:
            result["saved_path"] = self._save(result, texts, output_dir, filename)

        return result

    def _save(self, result: dict, texts: List[str], output_dir, filename) -> str:
        out_dir = Path(output_dir) if output_dir else self.config.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = filename or f"text_embedding_{int(time.time())}"
        npz_path = out_dir / f"{stem}.npz"
        meta_path = out_dir / f"{stem}.json"

        np.savez(
            npz_path,
            text_embedding=np.array(result["text_embedding"], dtype=object) if isinstance(result["text_embedding"][0], list) and isinstance(result["text_embedding"][0][0], list) else np.array(result["text_embedding"]),
            pooled_embedding=np.array(result["pooled_embedding"]),
        )

        meta = {
            "texts": texts,
            "model": self.config.MODEL_NAME,
            "hidden_dim": result["hidden_dim"],
            "sequence_length": result["sequence_length"],
            "arrays_file": npz_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

        print(f"[text_encoder] saved: {npz_path}")
        return str(npz_path)


_default_encoder = TextEncoder()


def encode_text(text: Union[str, List[str]], **kwargs):
    """Convenience wrapper using a shared default encoder instance."""
    return _default_encoder.encode(text, **kwargs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('Usage: python text_encoder.py "Your text here"')
        sys.exit(1)

    output = encode_text(sys.argv[1], save=True)
    print(f"Device           : {_default_encoder.device}")
    print(f"Model            : {_default_encoder.config.MODEL_NAME}")
    print(f"Hidden dim       : {output['hidden_dim']}")
    print(f"Sequence length  : {output['sequence_length']}")
    print(f"Tokens           : {output['tokens']}")
    print(f"Saved to         : {output['saved_path']}")