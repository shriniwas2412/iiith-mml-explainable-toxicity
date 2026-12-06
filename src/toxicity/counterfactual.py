"""Training-time identity-bias mitigations: counterfactual augmentation and identity masking.

Both use the identity lexicon from `toxicity.lexicon` (Dixon et al. 2018 terms with their
axes, plus the Indian caste, religion and region terms of Bhatt et al. 2022).

Counterfactual data augmentation (CDA; Lu et al. 2020, Dixon et al. 2018 discuss the same
idea for toxicity): every training comment that mentions an identity term gets `copies`
extra copies in which each mentioned term is swapped for another term of the same axis
(e.g. "muslim" -> "hindu", "gay" -> "lesbian"). Labels are copied unchanged, so the model
sees the same comment, with the same labels, under several identities.
With `nontoxic_only=True` only comments with no positive label are copied ("non-toxic-only
CDA"): identity terms gain harmless contexts, but no toxic comment is copied onto other
identities, so the toxic signal of one group is not spread across its whole axis.

Identity masking ("blindness"): every identity term is replaced by one fixed word
("person" by default) in training and again at prediction time, so the model cannot use
the term at all. The patterns are saved with the model (see `IdentityMasker.to_dict`), so
scoring does not depend on the lexicon files being present later.

Matching is case-insensitive and on letter/digit boundaries, longest term first, so
"african american" is one mention and "gayety" is not a mention of "gay". Some terms are
also ordinary words ("old", "black", "straight"); they are left out by default
(`AMBIGUOUS_TERMS`), since swapping or masking them would mostly edit unrelated text.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import ID_COL, LABELS, TEXT_COL

# Lexicon terms that are mostly ordinary words in Wikipedia talk comments.
AMBIGUOUS_TERMS = ("black", "white", "old", "older", "young", "younger", "straight")
TERM_SETS = ("dixon", "india")
MAX_DRAWS = 5


def swap_groups(
    terms: pd.DataFrame,
    term_sets: Sequence[str] = TERM_SETS,
    exclude: Iterable[str] = AMBIGUOUS_TERMS,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """(axis of every searchable pattern, sorted replacement surfaces per axis).

    `terms` is `load_identity_terms()` output. Axes with the same name in two term sets
    (religion) are merged, so "muslim" can become "hindu" or "catholic". The replacement
    surface of an Indian term is its corrected spelling when it has one.
    """
    exclude = {t.lower() for t in exclude}
    rows = terms[terms["term_set"].isin(term_sets)]
    axis_of: dict[str, str] = {}
    surfaces: dict[str, set[str]] = {}
    for (_, axis, identity), group in rows.groupby(["term_set", "axis", "identity"], sort=True):
        patterns = [p.lower() for p in group["pattern"]]
        if identity.lower() in exclude or any(p in exclude for p in patterns):
            continue
        surface = next((p for p in patterns if p != identity.lower()), identity.lower())
        surfaces.setdefault(axis, set()).add(surface)
        for p in patterns:
            axis_of.setdefault(p, axis)
    return axis_of, {axis: sorted(s) for axis, s in surfaces.items()}


def compile_terms(patterns: Iterable[str]) -> re.Pattern:
    """One case-insensitive regex for all patterns, longest first, on letter/digit boundaries."""
    ordered = sorted({p.lower() for p in patterns}, key=lambda p: (-len(p), p))
    if not ordered:
        return re.compile(r"(?!x)x")  # matches nothing
    body = "|".join(re.escape(p) for p in ordered)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z0-9])", re.IGNORECASE)


def match_case(source: str, target: str) -> str:
    """Give `target` the capitalisation of `source` (UPPER, Title, Capitalised or lower)."""
    if len(source) > 1 and source.isupper():
        return target.upper()
    if " " in source and source.istitle():
        return target.title()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def swap_terms(text: str, regex: re.Pattern, axis_of: dict[str, str], surfaces: dict[str, list[str]],
               rng: np.random.Generator) -> str | None:
    """One counterfactual of `text`, or None if it mentions no swappable term.

    Every mention is replaced by another term of its axis; the same term gets the same
    replacement everywhere in the text, and different terms get different replacements
    when the axis has enough terms.
    """
    chosen: dict[str, str] = {}

    def replace(m: re.Match) -> str:
        found = m.group(0)
        key = found.lower()
        if key not in chosen:
            pool = [s for s in surfaces.get(axis_of[key], []) if s != key]
            # Prefer a term not already used for another mention, so two terms stay distinct.
            options = [s for s in pool if s not in chosen.values()] or pool
            if not options:
                return found
            chosen[key] = options[int(rng.integers(len(options)))]
        return match_case(found, chosen[key])

    out = regex.sub(replace, text)
    return out if chosen else None


def counterfactual_augment(
    df: pd.DataFrame,
    terms: pd.DataFrame,
    copies: int = 2,
    seed: int = 0,
    term_sets: Sequence[str] = TERM_SETS,
    exclude: Iterable[str] = AMBIGUOUS_TERMS,
    text_col: str = TEXT_COL,
    nontoxic_only: bool = False,
    label_cols: Sequence[str] = LABELS,
) -> tuple[pd.DataFrame, dict]:
    """Append `copies` counterfactual copies of every row that mentions a swappable term.

    With `nontoxic_only`, only rows whose `label_cols` are all 0 are copied; mentions in
    toxic rows are still counted (rows_with_identity_toxic_skipped).

    Copies keep all label columns, get the id "<id>_cda<k>" and a different random swap each.
    If a few draws give no text that differs from the earlier copies of the row (an axis
    with two terms has only one counterfactual), that copy is dropped. Returns the original rows followed by the new ones, and counts for the log.
    """
    if copies < 1:
        raise ValueError("copies must be at least 1")
    exclude = tuple(exclude)
    axis_of, surfaces = swap_groups(terms, term_sets, exclude)
    regex = compile_terms(axis_of)
    rng = np.random.default_rng(seed)
    texts = df[text_col].astype(str).tolist()
    eligible = np.ones(len(df), dtype=bool)
    if nontoxic_only:
        missing = [c for c in label_cols if c not in df.columns]
        if missing:
            raise ValueError(f"nontoxic_only needs the label columns, missing: {missing}")
        eligible = (df[list(label_cols)].to_numpy().sum(axis=1) == 0)
    new_rows, sources, per_axis, skipped = [], set(), {}, 0
    for i, text in enumerate(texts):
        found = {m.group(0).lower() for m in regex.finditer(text)}
        if not found:
            continue
        if not eligible[i]:
            skipped += 1
            continue
        seen = {text}
        for k in range(1, copies + 1):
            # A few draws to find a variant not made yet (small axes repeat quickly).
            for _ in range(MAX_DRAWS):
                swapped = swap_terms(text, regex, axis_of, surfaces, rng)
                if swapped is None or swapped not in seen:
                    break
            if swapped is None or swapped in seen:
                continue
            seen.add(swapped)
            row = df.iloc[i].copy()
            row[text_col] = swapped
            if ID_COL in row.index:
                row[ID_COL] = f"{row[ID_COL]}_cda{k}"
            new_rows.append(row)
            sources.add(i)
        for axis in {axis_of[t] for t in found}:
            per_axis[axis] = per_axis.get(axis, 0) + 1
    added = pd.DataFrame(new_rows, columns=df.columns)
    out = pd.concat([df, added], ignore_index=True)
    stats = {
        "copies": copies,
        "seed": seed,
        "term_sets": list(term_sets),
        "excluded_terms": sorted(exclude),
        "rows_in": len(df),
        "rows_with_identity": len(sources),
        "rows_added": len(added),
        "rows_out": len(out),
        "rows_with_identity_by_axis": dict(sorted(per_axis.items())),
    }
    if nontoxic_only:
        stats["nontoxic_only"] = True
        stats["rows_with_identity_toxic_skipped"] = skipped
    return out, stats


class IdentityMasker:
    """Replace every identity-term mention with one fixed word."""

    def __init__(self, patterns: Iterable[str], token: str = "person"):
        self.patterns = sorted({p.lower() for p in patterns})
        self.token = token
        if token.lower() in self.patterns:
            raise ValueError(f"The mask word '{token}' is itself an identity term")
        self.regex = compile_terms(self.patterns)

    @classmethod
    def from_terms(cls, terms: pd.DataFrame, token: str = "person", term_sets: Sequence[str] = TERM_SETS,
                   exclude: Iterable[str] = AMBIGUOUS_TERMS) -> "IdentityMasker":
        axis_of, _ = swap_groups(terms, term_sets, exclude)
        return cls(axis_of, token)

    def __call__(self, text: str) -> str:
        return self.regex.sub(self.token, text)

    def transform(self, texts: Iterable[str]) -> list[str]:
        return [self(str(t)) for t in texts]

    def count(self, texts: Iterable[str]) -> int:
        """Number of texts with at least one mention."""
        return sum(1 for t in texts if self.regex.search(str(t)))

    def to_dict(self) -> dict:
        return {"token": self.token, "patterns": self.patterns}

    @classmethod
    def from_dict(cls, d: dict) -> "IdentityMasker":
        return cls(d["patterns"], d.get("token", "person"))
