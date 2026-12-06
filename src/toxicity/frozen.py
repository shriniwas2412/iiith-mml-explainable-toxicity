"""A frozen pre-trained encoder with a linear probe on top: the "no fine-tuning" reference.

The encoder (e.g. distilbert-base-uncased) is never trained. Its last hidden layer is pooled
(mean over real tokens, or [CLS]), standardised, and fed to one logistic regression per label
fitted with scikit-learn. The fitted probe is folded into a torch module
(`FrozenProbeClassifier`), so the frozen model scores text and is explained with Integrated
Gradients exactly like a fine-tuned one. Comparing the two separates bias already present in
the pre-trained representation from bias added by fine-tuning.

Folder layout (written by `save_frozen_probe`): the encoder and tokenizer files, probe.pt
(weight, bias, mean, scale) and frozen_probe.json (base model name, pooling, settings).
Load it with `load_frozen_probe` or the scorer spec `frozen:<folder>`.
"""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from .config import LABELS

PROBE_FILE = "probe.pt"
SETTINGS_FILE = "frozen_probe.json"
POOLINGS = ("mean", "cls")


def _pool(hidden, mask, pooling: str):
    if pooling == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)


def pooled_features(encoder, tokenizer, texts: Sequence[str], pooling: str = "mean", batch_size: int = 128,
                    max_length: int = 256) -> np.ndarray:
    """Pooled last-layer states, one row per text in input order (batched by length; fp16 on CUDA)."""
    import torch

    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}")
    device = next(encoder.parameters()).device
    encoder.eval()
    enc = tokenizer(list(texts), truncation=True, max_length=max_length)
    order = np.argsort([len(ids) for ids in enc["input_ids"]], kind="stable")
    out = np.zeros((len(order), encoder.config.hidden_size if hasattr(encoder.config, "hidden_size") else encoder.config.dim),
                   dtype=np.float32)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda"
                else contextlib.nullcontext())
    with torch.inference_mode(), autocast:
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = tokenizer.pad({k: [enc[k][i] for i in rows] for k in ("input_ids", "attention_mask")},
                                  return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            hidden = encoder(**batch).last_hidden_state
            out[rows] = _pool(hidden.float(), batch["attention_mask"], pooling).cpu().numpy()
    return out


def fit_probe(X: np.ndarray, Y: np.ndarray, C: float = 1.0, class_weight: str | None = "balanced",
              seed: int = 42) -> dict:
    """Standardise, then one logistic regression per label. Returns arrays for `FrozenProbeClassifier`."""
    from sklearn.linear_model import LogisticRegression

    mean = X.mean(0)
    scale = X.std(0)
    scale[scale < 1e-6] = 1.0
    Z = (X - mean) / scale
    weight = np.zeros((Y.shape[1], X.shape[1]), dtype=np.float32)
    bias = np.zeros(Y.shape[1], dtype=np.float32)
    for j in range(Y.shape[1]):
        if Y[:, j].min() == Y[:, j].max():  # one class only: constant score
            bias[j] = 10.0 if Y[0, j] else -10.0
            continue
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=seed)
        clf.fit(Z, Y[:, j])
        weight[j], bias[j] = clf.coef_.ravel(), clf.intercept_[0]
    return {"weight": weight, "bias": bias, "mean": mean.astype(np.float32), "scale": scale.astype(np.float32)}


def _module_class():
    import torch
    from torch import nn

    class FrozenProbeClassifier(nn.Module):
        """Frozen encoder + pooling + standardisation + linear head; returns `.logits` like a HF classifier."""

        def __init__(self, encoder, probe: dict, pooling: str = "mean"):
            super().__init__()
            self.encoder = encoder
            self.pooling = pooling
            self.register_buffer("mean", torch.as_tensor(probe["mean"], dtype=torch.float32))
            self.register_buffer("scale", torch.as_tensor(probe["scale"], dtype=torch.float32))
            weight = torch.as_tensor(probe["weight"], dtype=torch.float32)
            self.head = nn.Linear(weight.shape[1], weight.shape[0])
            with torch.no_grad():
                self.head.weight.copy_(weight)
                self.head.bias.copy_(torch.as_tensor(probe["bias"], dtype=torch.float32))
            self.config = copy.deepcopy(encoder.config)
            self.config.num_labels = len(LABELS)
            self.config.id2label = dict(enumerate(LABELS))
            for p in self.parameters():
                p.requires_grad_(False)

        def get_input_embeddings(self):
            return self.encoder.get_input_embeddings()

        def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **_):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds).last_hidden_state
            if attention_mask is None:
                attention_mask = torch.ones(hidden.shape[:2], device=hidden.device)
            z = (_pool(hidden.float(), attention_mask, self.pooling) - self.mean) / self.scale
            return SimpleNamespace(logits=self.head(z))

    return FrozenProbeClassifier


def build_classifier(encoder, probe: dict, pooling: str = "mean"):
    return _module_class()(encoder, probe, pooling)


def save_frozen_probe(folder: str | Path, encoder, tokenizer, probe: dict, settings: dict) -> None:
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    torch.save({k: torch.as_tensor(v) for k, v in probe.items()}, folder / PROBE_FILE)
    (folder / SETTINGS_FILE).write_text(json.dumps(settings, indent=2))


def load_frozen_probe(folder: str | Path, device=None):
    """(classifier module on `device`, tokenizer, settings)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .scoring import pick_device

    folder = Path(folder)
    settings = json.loads((folder / SETTINGS_FILE).read_text())
    encoder = AutoModel.from_pretrained(folder)
    probe = {k: v.numpy() for k, v in torch.load(folder / PROBE_FILE, map_location="cpu").items()}
    model = build_classifier(encoder, probe, settings.get("pooling", "mean")).to(pick_device(device))
    return model.eval(), AutoTokenizer.from_pretrained(folder), settings
