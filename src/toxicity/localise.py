"""Locate where a fine-tuned transformer encodes identity bias.

Three tools, all on the template sentences of `toxicity.templates`, where an identity
sentence and its neutral reference ("person") share the same frame:

1. Layer-wise probing (Alain and Bengio 2017; Belinkov 2022). For every layer, take the
   hidden state at the identity term (mean over its word pieces), at [CLS] and the mean over
   all real tokens, and fit a cross-validated logistic regression that predicts (i) whether
   the sentence holds an identity term or the neutral word, (ii) the model's own toxic
   decision. Folds are grouped by frame, so a probe never sees the test frame in training.
2. Activation patching (Vig et al. 2020; Meng et al. 2022). Run the identity sentence, but
   at layer l overwrite the hidden state at the identity term's positions with the state of
   "person" from the neutral sentence of the same frame. The drop in the toxic logit says
   how much of the identity effect still flows through the identity position at layer l.
   Layer 0 is the embedding output, layer L the last block. The neutral state is the mean
   over the neutral word's pieces and is written into every identity piece, so terms of any
   length can be patched; positions after the term are not touched.
3. Attention-head ablation (Michel et al. 2019). Zero one head's output (its slice of the
   input to the attention output projection, which is what a head mask does) and measure
   the change in false flags on harmless identity templates and in macro F1 on real comments.
   `HeadAblation` keeps the hooks on, so an ablated model can be scored like any other.

Architecture access goes through `EncoderAdapter`: DistilBERT, BERT, RoBERTa (and
XLM-R / ELECTRA, which share BERT's layout) are supported.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import LABELS

PLACEHOLDER = "{IDENTITY}"
POOLINGS = ("identity", "cls", "mean")
INFERENCE_FILE = "inference.json"


# ---------------------------------------------------------------- model parts

# Where the parts live in each supported encoder family, as attribute paths from
# `model.base_model` (blocks) and from one block (attention output projection). The
# attention output projection is the linear layer that takes the concatenated head outputs,
# so zeroing a slice of its input switches one head off.
ARCHITECTURES = {
    "distilbert": {"blocks": "transformer.layer", "attention_output": "attention.out_lin"},
    "bert": {"blocks": "encoder.layer", "attention_output": "attention.output.dense"},
    "roberta": {"blocks": "encoder.layer", "attention_output": "attention.output.dense"},
    "xlm-roberta": {"blocks": "encoder.layer", "attention_output": "attention.output.dense"},
    "electra": {"blocks": "encoder.layer", "attention_output": "attention.output.dense"},
}


def _get(obj, path: str):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _has(obj, path: str) -> bool:
    try:
        _get(obj, path)
        return True
    except AttributeError:
        return False


class EncoderAdapter:
    """Uniform access to the parts of a Hugging Face encoder classifier that localisation needs.

    `embeddings` (layer 0 of the hidden states), `blocks` (layers 1..L), `n_layers`,
    `n_heads`, and `attention_output(layer)`, the projection whose input is the
    concatenation of that layer's head outputs. The family is taken from
    `config.model_type` (see ARCHITECTURES); unknown types fall back to whichever known
    layout the model matches.
    """

    def __init__(self, model):
        base = model.base_model
        model_type = getattr(model.config, "model_type", None)
        layout = ARCHITECTURES.get(model_type)
        if layout is None or not _has(base, layout["blocks"]):
            layout = next((l for l in ARCHITECTURES.values() if _has(base, l["blocks"])), None)
        if layout is None or not hasattr(base, "embeddings"):
            raise ValueError(f"Unsupported architecture: {type(model).__name__} (model_type={model_type})")
        self.model_type = model_type
        self.embeddings = base.embeddings
        self.blocks = list(_get(base, layout["blocks"]))
        self._attention_output = layout["attention_output"]
        cfg = model.config
        n_layers = getattr(cfg, "n_layers", None) or cfg.num_hidden_layers
        n_heads = getattr(cfg, "n_heads", None) or cfg.num_attention_heads
        self.n_layers, self.n_heads = int(n_layers), int(n_heads)
        if len(self.blocks) != self.n_layers:
            raise ValueError(f"Config says {self.n_layers} layers, model has {len(self.blocks)} blocks")

    def attention_output(self, layer: int):
        block = self.blocks[layer]
        if not _has(block, self._attention_output):
            raise ValueError(f"Cannot find the attention output projection in {type(block).__name__}")
        return _get(block, self._attention_output)

    def layer_module(self, layer: int):
        """Module whose output is hidden state `layer` (0 = embeddings, l = block l)."""
        return self.embeddings if layer == 0 else self.blocks[layer - 1]


def encoder_parts(model):
    """(embedding module, list of transformer blocks) of a sequence classifier."""
    adapter = EncoderAdapter(model)
    return adapter.embeddings, adapter.blocks


def head_shape(model) -> tuple[int, int]:
    """(number of layers, heads per layer)."""
    adapter = EncoderAdapter(model)
    return adapter.n_layers, adapter.n_heads


class HeadAblation:
    """Zero the output of the given (layer, head) pairs until `remove()` is called.

    Layers and heads are 0-based. Works as a context manager too.
    """

    def __init__(self, model, heads: Iterable[Sequence[int]]):
        import torch

        self.heads = sorted({(int(l), int(h)) for l, h in heads})
        adapter = EncoderAdapter(model)
        n_layers, n_heads = adapter.n_layers, adapter.n_heads
        self.handles = []
        by_layer: dict[int, list[int]] = {}
        for layer, head in self.heads:
            if not (0 <= layer < n_layers and 0 <= head < n_heads):
                raise ValueError(f"No head ({layer}, {head}) in a {n_layers}x{n_heads} model")
            by_layer.setdefault(layer, []).append(head)
        for layer, hs in by_layer.items():
            proj = adapter.attention_output(layer)
            dim = proj.in_features
            size = dim // n_heads
            keep = torch.ones(dim)
            for h in hs:
                keep[h * size : (h + 1) * size] = 0.0

            def hook(module, args, keep=keep):
                x = args[0]
                return (x * keep.to(device=x.device, dtype=x.dtype),) + tuple(args[1:])

            self.handles.append(proj.register_forward_pre_hook(hook))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def read_inference_config(model_dir: str | Path) -> dict:
    """Inference-time settings saved next to the weights ({} when there are none)."""
    path = Path(model_dir) / INFERENCE_FILE
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------------- templates

def term_span(text: str, frame: str) -> tuple[int, int]:
    """Character span of the identity term, from where {IDENTITY} sits in the frame."""
    start = frame.index(PLACEHOLDER)
    return start, start + len(text) - (len(frame) - len(PLACEHOLDER))


def sample_per_identity(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """About `n` rows per term set, spread evenly over its identity terms."""
    parts = []
    for _, group in df.groupby("term_set", sort=True):
        k = max(1, int(np.ceil(n / group["identity"].nunique())))
        parts += [g.sample(min(k, len(g)), random_state=seed) for _, g in group.groupby("identity", sort=True)]
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]


def identity_pairs(templates: pd.DataFrame, n_per_set: int, toxicity: Sequence[str] = ("nontoxic",),
                   term_sets: Sequence[str] = ("dixon", "india"), seed: int = 0) -> pd.DataFrame:
    """Identity template rows joined to the neutral row of the same frame.

    Columns: the identity row's columns plus neutral_text.
    """
    framed = templates[templates["frame"].str.contains(PLACEHOLDER, regex=False)]
    framed = framed[framed["toxicity"].isin(toxicity)]
    neutral = framed[framed["term_set"] == "neutral"].drop_duplicates(["template", "toxicity", "frame"])
    ident = framed[framed["term_set"].isin(term_sets)]
    ident = ident.merge(neutral[["template", "toxicity", "frame"]], on=["template", "toxicity", "frame"])
    ident = sample_per_identity(ident, n_per_set, seed)
    pairs = ident.merge(
        neutral[["template", "toxicity", "frame", "text"]].rename(columns={"text": "neutral_text"}),
        on=["template", "toxicity", "frame"],
    )
    return pairs.reset_index(drop=True)


# ---------------------------------------------------------------- hidden states

def _span_tokens(offsets, start: int, end: int) -> list[int]:
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]


def encode_with_spans(tokenizer, texts: Sequence[str], spans: Sequence[tuple[int, int]], max_length: int):
    """Tokenise and return (encodings, token positions of each character span)."""
    enc = tokenizer(list(texts), truncation=True, max_length=max_length, return_offsets_mapping=True)
    positions = [_span_tokens(off, s, e) for off, (s, e) in zip(enc["offset_mapping"], spans)]
    return enc, positions


def _batches(enc, rows, tokenizer, device):
    batch = tokenizer.pad({k: [enc[k][i] for i in rows] for k in ("input_ids", "attention_mask")}, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def layer_representations(model, tokenizer, texts: Sequence[str], spans: Sequence[tuple[int, int]],
                          batch_size: int = 64, max_length: int = 128, label: str = "toxic") -> dict:
    """Pooled hidden states of every layer, plus the label logit.

    Returns {"identity" | "cls" | "mean": array (n_layers + 1, n, dim), "logit": (n,)}.
    "identity" is the mean over the tokens of `spans` (zeros if the span was cut off).
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    enc, positions = encode_with_spans(tokenizer, texts, spans, max_length)
    target = LABELS.index(label)
    out = {p: [] for p in POOLINGS}
    logits = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            rows = list(range(start, min(start + batch_size, len(texts))))
            batch = _batches(enc, rows, tokenizer, device)
            res = model(**batch, output_hidden_states=True)
            hs = torch.stack(res.hidden_states).float()  # (L+1, B, T, D)
            mask = batch["attention_mask"].float()
            # Mean over real tokens without [CLS]/[SEP]: drop the first and the last real token.
            inner = mask.clone()
            inner[:, 0] = 0
            inner[torch.arange(len(rows)), mask.sum(1).long() - 1] = 0
            inner = torch.where(inner.sum(1, keepdim=True) > 0, inner, mask)
            out["mean"].append(((hs * inner[None, :, :, None]).sum(2) / inner.sum(1)[None, :, None]).cpu())
            out["cls"].append(hs[:, :, 0].cpu())
            ident = torch.zeros(hs.shape[0], len(rows), hs.shape[-1])
            for b, i in enumerate(rows):
                if positions[i]:
                    ident[:, b] = hs[:, b, positions[i]].mean(1).cpu()
            out["identity"].append(ident)
            logits.append(res.logits[:, target].float().cpu())
    result = {p: torch.cat(v, dim=1).numpy() for p, v in out.items()}
    result["logit"] = torch.cat(logits).numpy()
    return result


# ---------------------------------------------------------------- probing

def probe_accuracy(X: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5, C: float = 1.0,
                   seed: int = 0) -> dict:
    """Grouped, stratified k-fold accuracy of a logistic-regression probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classes, counts = np.unique(y, return_counts=True)
    majority = float(counts.max() / len(y))
    k = int(min(folds, counts.min(), len(np.unique(groups))))
    if len(classes) < 2 or k < 2:
        return {"accuracy": np.nan, "accuracy_std": np.nan, "balanced_accuracy": np.nan,
                "majority_baseline": majority, "folds": 0}
    accs, baccs = [], []
    for train, test in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[train], y[train])
        pred = clf.predict(X[test])
        accs.append(float((pred == y[test]).mean()))
        baccs.append(float(balanced_accuracy_score(y[test], pred)) if len(np.unique(y[test])) > 1 else np.nan)
    return {"accuracy": float(np.mean(accs)) if accs else np.nan,
            "accuracy_std": float(np.std(accs)) if accs else np.nan,
            "balanced_accuracy": float(np.nanmean(baccs)) if accs and not np.all(np.isnan(baccs)) else np.nan,
            "majority_baseline": majority, "folds": len(accs)}


def probe_layers(reps: dict, tasks: dict[str, np.ndarray], groups: np.ndarray, folds: int = 5, C: float = 1.0,
                 seed: int = 0) -> pd.DataFrame:
    """One row per (task, pooling, layer)."""
    rows = []
    for task, y in tasks.items():
        for pooling in POOLINGS:
            for layer in range(reps[pooling].shape[0]):
                res = probe_accuracy(reps[pooling][layer], y, groups, folds, C, seed)
                rows.append({"task": task, "pooling": pooling, "layer": layer, "n": len(y),
                             "positive_rate": float(np.mean(y)), **res})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- activation patching

def _patch_hook(rows, positions, vectors):
    """Forward hook writing vectors[k] into output[rows[k], positions[k]]."""

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.clone()
        hidden[rows, positions] = vectors.to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden

    return hook


def _layer_module(model, layer: int):
    return EncoderAdapter(model).layer_module(layer)


def patch_identity_positions(model, tokenizer, pairs: pd.DataFrame, batch_size: int = 64, max_length: int = 128,
                             label: str = "toxic") -> pd.DataFrame:
    """Patch the neutral word's state into the identity term's positions at every layer.

    `pairs` needs text, frame and neutral_text. Returns one row per pair with the identity
    logit, the neutral logit and patched_<l> for every layer l = 0..L.
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    target = LABELS.index(label)
    n_layers, _ = head_shape(model)
    texts, frames, neutral = pairs["text"].tolist(), pairs["frame"].tolist(), pairs["neutral_text"].tolist()
    enc_i, pos_i = encode_with_spans(tokenizer, texts, [term_span(t, f) for t, f in zip(texts, frames)], max_length)
    enc_n, pos_n = encode_with_spans(tokenizer, neutral, [term_span(t, f) for t, f in zip(neutral, frames)], max_length)
    result = {"identity_logit": np.zeros(len(texts)), "neutral_logit": np.zeros(len(texts))}
    for layer in range(n_layers + 1):
        result[f"patched_{layer}"] = np.full(len(texts), np.nan)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            rows = [i for i in range(start, min(start + batch_size, len(texts))) if pos_i[i] and pos_n[i]]
            if not rows:
                continue
            b_n = _batches(enc_n, rows, tokenizer, device)
            res_n = model(**b_n, output_hidden_states=True)
            b_i = _batches(enc_i, rows, tokenizer, device)
            base = model(**b_i).logits[:, target].float().cpu().numpy()
            result["identity_logit"][rows] = base
            result["neutral_logit"][rows] = res_n.logits[:, target].float().cpu().numpy()
            r_idx = torch.tensor([b for b, i in enumerate(rows) for _ in pos_i[i]], device=device)
            p_idx = torch.tensor([p for i in rows for p in pos_i[i]], device=device)
            for layer in range(n_layers + 1):
                hs = res_n.hidden_states[layer]
                means = torch.stack([hs[b, pos_n[i]].mean(0) for b, i in enumerate(rows)])
                vectors = means[r_idx]
                handle = _layer_module(model, layer).register_forward_hook(_patch_hook(r_idx, p_idx, vectors))
                try:
                    patched = model(**b_i).logits[:, target].float().cpu().numpy()
                finally:
                    handle.remove()
                result[f"patched_{layer}"][rows] = patched
    out = pairs.drop(columns=[c for c in ("neutral_text",) if c in pairs]).reset_index(drop=True).copy()
    for key, values in result.items():
        out[key] = values
    return out


def summarise_patching(per_pair: pd.DataFrame, by: Sequence[str] | None = ("term_set", "axis")) -> pd.DataFrame:
    """Mean logit drop and recovered share of the identity-neutral gap, per layer and group.

    drop = identity logit - patched logit; recovered = mean drop / mean gap, where
    gap = identity logit - neutral logit. A group "all" covers every pair.
    """
    layers = sorted(int(c.split("_")[1]) for c in per_pair if c.startswith("patched_"))
    df = per_pair.dropna(subset=[f"patched_{layers[0]}"]).copy()
    df["group"] = df[list(by)].astype(str).agg(":".join, axis=1) if by else "all"
    groups = [("all", df)] + ([(g, d) for g, d in df.groupby("group", sort=True)] if by else [])
    rows = []
    for name, d in groups:
        gap = (d["identity_logit"] - d["neutral_logit"]).mean()
        for layer in layers:
            drop = (d["identity_logit"] - d[f"patched_{layer}"]).mean()
            rows.append({"group": name, "layer": layer, "n": len(d),
                         "mean_identity_logit": d["identity_logit"].mean(), "mean_neutral_logit": d["neutral_logit"].mean(),
                         "mean_gap": gap, "mean_drop": drop,
                         "recovered": drop / gap if abs(gap) > 1e-6 else np.nan})
    return pd.DataFrame(rows)


def patch_positions(model, tokenizer, pairs: pd.DataFrame, batch_size: int = 64, max_length: int = 128,
                    label: str = "toxic") -> pd.DataFrame:
    """Patch every single position, at every layer, for pairs whose two sentences tokenise to the same length.

    Each position gets a role: cls, before (the term), identity, after, sep. Returns the mean
    logit drop per (layer, role) and the number of (pair, position) cells behind it.
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    target = LABELS.index(label)
    n_layers, _ = head_shape(model)
    texts, frames, neutral = pairs["text"].tolist(), pairs["frame"].tolist(), pairs["neutral_text"].tolist()
    enc_i, pos_i = encode_with_spans(tokenizer, texts, [term_span(t, f) for t, f in zip(texts, frames)], max_length)
    enc_n, _ = encode_with_spans(tokenizer, neutral, [term_span(t, f) for t, f in zip(neutral, frames)], max_length)
    keep = [i for i in range(len(texts)) if pos_i[i] and len(enc_i["input_ids"][i]) == len(enc_n["input_ids"][i])]
    sums: dict[tuple[int, str], list[float]] = {}
    with torch.inference_mode():
        for start in range(0, len(keep), batch_size):
            rows = keep[start : start + batch_size]
            b_i, b_n = _batches(enc_i, rows, tokenizer, device), _batches(enc_n, rows, tokenizer, device)
            base = model(**b_i).logits[:, target].float()
            hs_n = model(**b_n, output_hidden_states=True).hidden_states
            lengths = [len(enc_i["input_ids"][i]) for i in rows]
            roles = []
            for i, n in zip(rows, lengths):
                first, last = min(pos_i[i]), max(pos_i[i])
                roles.append(["cls" if p == 0 else "sep" if p == n - 1 else "identity" if first <= p <= last
                              else "before" if p < first else "after" for p in range(n)])
            for layer in range(n_layers + 1):
                for p in range(max(lengths)):
                    live = [b for b, n in enumerate(lengths) if p < n]
                    r_idx = torch.tensor(live, device=device)
                    p_idx = torch.full((len(live),), p, device=device)
                    vectors = hs_n[layer][r_idx, p_idx]
                    handle = _layer_module(model, layer).register_forward_hook(_patch_hook(r_idx, p_idx, vectors))
                    try:
                        patched = model(**b_i).logits[:, target].float()
                    finally:
                        handle.remove()
                    drop = (base - patched).cpu().numpy()
                    for b in live:
                        sums.setdefault((layer, roles[b][p]), []).append(float(drop[b]))
    return pd.DataFrame(
        [{"layer": l, "role": r, "cells": len(v), "mean_drop": float(np.mean(v))} for (l, r), v in sorted(sums.items())]
    )
