"""ERASER-style faithfulness of word attributions (DeYoung et al., 2020).

For one comment, one label and one ranking of its words (most important first), keep the
top k% of the words as the "rationale" (at least one word). Then

    comprehensiveness = p(full text) - p(text with the rationale deleted)
    sufficiency       = p(full text) - p(rationale words only)

A faithful explanation has high comprehensiveness (deleting what it points at lowers the
score) and low sufficiency (the words it points at keep the score up on their own). AOPC is
the mean over the k values. Words are deleted by their character spans, so the remaining
text is otherwise unchanged; the rationale-only text joins the kept words with spaces in
their original order.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import numpy as np
import pandas as pd

Span = tuple[int, int]
WORD = re.compile(r"\w+", re.UNICODE)


def word_spans(text: str) -> list[Span]:
    """Spans of the letter/digit runs of `text` (the units of the linear explainer)."""
    return [m.span() for m in WORD.finditer(text)]


def rationale_size(n_words: int, pct: float) -> int:
    return 0 if n_words == 0 else min(n_words, max(1, math.ceil(n_words * pct / 100)))


def top_spans(spans: Sequence[Span], scores: Sequence[float], k: int) -> list[Span]:
    """The k spans with the highest score (ties keep text order), returned in text order."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:k]
    return [spans[i] for i in sorted(order)]


def delete_spans(text: str, spans: Sequence[Span]) -> str:
    out, last = [], 0
    for s, e in sorted(spans):
        out.append(text[last:s])
        last = e
    out.append(text[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


def keep_spans(text: str, spans: Sequence[Span]) -> str:
    return " ".join(text[s:e] for s, e in sorted(spans))


def erasure_scores(
    texts: Sequence[str],
    spans: Sequence[Sequence[Span]],
    scores: Sequence[Sequence[float]],
    score_fn: Callable[[list[str]], np.ndarray],
    pcts: Sequence[float] = (10, 20, 50),
    method: str = "method",
) -> pd.DataFrame:
    """Comprehensiveness and sufficiency of one ranking for every text and every k.

    `score_fn` maps a list of texts to the label probability. All variants are scored in one call.
    Returns one row per (text, pct).
    """
    batch, meta = [], []
    for i, (text, sp, sc) in enumerate(zip(texts, spans, scores)):
        if len(sp) != len(sc):
            raise ValueError(f"Text {i}: {len(sp)} spans but {len(sc)} scores")
        batch.append(text)
        for pct in pcts:
            k = rationale_size(len(sp), pct)
            chosen = top_spans(sp, sc, k)
            batch += [delete_spans(text, chosen), keep_spans(text, chosen)]
            meta.append((i, pct, len(sp), k))
    probs = np.asarray(score_fn(batch), dtype=float)
    rows, pos = [], 0
    per_text = 1 + 2 * len(pcts)
    for i in range(len(texts)):
        full = probs[pos]
        for j, pct in enumerate(pcts):
            _, _, n_words, k = meta[i * len(pcts) + j]
            p_comp, p_suff = probs[pos + 1 + 2 * j], probs[pos + 2 + 2 * j]
            rows.append({"text_index": i, "method": method, "pct": pct, "n_words": n_words, "n_rationale": k,
                         "p_full": full, "p_deleted": p_comp, "p_rationale_only": p_suff,
                         "comprehensiveness": full - p_comp, "sufficiency": full - p_suff})
        pos += per_text
    return pd.DataFrame(rows)


def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)
    out = g[["comprehensiveness", "sufficiency"]].mean()
    n = g.size()
    for metric in ("comprehensiveness", "sufficiency"):
        out[f"{metric}_se"] = g[metric].std(ddof=1) / np.sqrt(n)
    out.insert(0, "n", n)
    return out.reset_index()


def summarise(per_text: pd.DataFrame) -> pd.DataFrame:
    """Mean (and standard error) per method and pct, plus an "aopc" row per method."""
    by_pct = _agg(per_text, ["method", "pct"])
    by_pct["pct"] = by_pct["pct"].astype(str)
    per_method_text = per_text.groupby(["method", "text_index"], sort=False)[["comprehensiveness", "sufficiency"]].mean()
    aopc = _agg(per_method_text.reset_index(), ["method"])
    aopc["pct"] = "aopc"
    columns = ["method", "pct", "n", "comprehensiveness", "comprehensiveness_se", "sufficiency", "sufficiency_se"]
    return pd.concat([by_pct[columns], aopc[columns]], ignore_index=True)
