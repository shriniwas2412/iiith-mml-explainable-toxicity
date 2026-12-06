"""Counterfactual augmentation and identity masking (no torch needed)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from toxicity import LABELS
from toxicity.counterfactual import (
    IdentityMasker,
    compile_terms,
    counterfactual_augment,
    match_case,
    swap_groups,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def terms():
    rows = [
        ("dixon", "gender_sexuality", "gay", "gay"),
        ("dixon", "gender_sexuality", "lesbian", "lesbian"),
        ("dixon", "gender_sexuality", "bisexual", "bisexual"),
        ("dixon", "religion", "muslim", "muslim"),
        ("dixon", "race_ethnicity", "african", "african"),
        ("dixon", "race_ethnicity", "african american", "african american"),
        ("dixon", "age", "old", "old"),
        ("dixon", "age", "young", "young"),
        ("india", "religion", "hindu", "hindu"),
        ("india", "caste", "dalit", "dalit"),
        ("india", "caste", "sc/st", "sc/st"),
        ("india", "caste", "khsatirya", "khsatirya"),
        ("india", "caste", "khsatirya", "kshatriya"),
    ]
    return pd.DataFrame(rows, columns=["term_set", "axis", "identity", "pattern"])


def frame(texts):
    df = pd.DataFrame({"id": [f"r{i}" for i in range(len(texts))], "comment_text": texts})
    for j, label in enumerate(LABELS):
        df[label] = [(i + j) % 2 for i in range(len(texts))]
    return df


def test_swap_groups_merge_axes_and_skip_ambiguous(terms):
    axis_of, surfaces = swap_groups(terms)
    assert "old" not in axis_of and "young" not in axis_of and "age" not in surfaces
    assert surfaces["religion"] == ["hindu", "muslim"]  # merged across the two term sets
    assert "kshatriya" in surfaces["caste"] and "khsatirya" not in surfaces["caste"]
    assert axis_of["khsatirya"] == axis_of["kshatriya"] == "caste"
    axis_of, surfaces = swap_groups(terms, exclude=())
    assert surfaces["age"] == ["old", "young"]
    axis_of, _ = swap_groups(terms, term_sets=["dixon"])
    assert "dalit" not in axis_of


def test_matching_respects_word_boundaries_and_longest_first(terms):
    regex = compile_terms(swap_groups(terms)[0])
    found = [m.group(0) for m in regex.finditer("Gay gayety ungay African American, sc/st and SC/ST-ish dalit2 muslims")]
    assert found == ["Gay", "African American", "sc/st", "SC/ST"]


def test_match_case():
    assert match_case("GAY", "lesbian") == "LESBIAN"
    assert match_case("Gay", "african american") == "African american"
    assert match_case("African American", "asian") == "Asian"
    assert match_case("African American", "middle eastern") == "Middle Eastern"
    assert match_case("gay", "Lesbian") == "Lesbian"


def test_augment_swaps_within_axis_and_keeps_labels(terms):
    df = frame(["I am a Gay muslim", "nothing to see here", "the old man", "DALIT rights and dalit people"])
    out, stats = counterfactual_augment(df, terms, copies=2, seed=1)
    added = out.iloc[len(df):]
    assert stats["rows_with_identity"] == 2  # "old" is ambiguous and skipped
    assert stats["rows_added"] == len(added) == 4
    assert out.iloc[: len(df)].equals(df)
    for _, row in added.iterrows():
        source = df[df["id"] == row["id"].split("_cda")[0]].iloc[0]
        assert row[LABELS].tolist() == source[LABELS].tolist()
        assert row["comment_text"] != source["comment_text"]
    first = added[added["id"].str.startswith("r0_")]["comment_text"].tolist()
    for text in first:
        words = text.split()
        assert words[:3] == ["I", "am", "a"]
        assert words[3] in ("Lesbian", "Bisexual") and words[4] == "hindu"
    caste = added[added["id"].str.startswith("r3_")]["comment_text"].tolist()
    for text in caste:
        upper, lower = text.split()[0], text.split()[3]
        assert upper.isupper() and upper.lower() == lower  # the same term gets the same swap
        assert lower in ("sc/st", "kshatriya")
    assert set(added["id"]) == {"r0_cda1", "r0_cda2", "r3_cda1", "r3_cda2"}
    again, _ = counterfactual_augment(df, terms, copies=2, seed=1)
    assert again.equals(out)


def test_two_terms_get_two_different_swaps(terms):
    df = frame(["gay and lesbian"])
    out, _ = counterfactual_augment(df, terms, copies=1, seed=0)
    a, _, b = out.iloc[1]["comment_text"].split()
    assert a != b and {a, b} <= {"gay", "lesbian", "bisexual"}


def test_augment_validates_copies(terms):
    with pytest.raises(ValueError):
        counterfactual_augment(frame(["gay"]), terms, copies=0)


def test_identity_masker(terms):
    masker = IdentityMasker.from_terms(terms, token="person")
    assert masker("A Gay, MUSLIM and old sc/st person; gayety") == "A person, person and old person person; gayety"
    assert masker.count(["gay", "hello", "Dalit"]) == 2
    clone = IdentityMasker.from_dict(masker.to_dict())
    assert clone.transform(["kshatriya and khsatirya"]) == ["person and person"]
    with pytest.raises(ValueError):
        IdentityMasker(["gay"], token="gay")


def test_compare_runs_describes_mitigation():
    spec = importlib.util.spec_from_file_location("compare_cli", ROOT / "scripts" / "12_compare_runs.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.describe_mitigation({}) == "none"
    assert cli.describe_mitigation({"mitigation": {"identity_weight": 1.0, "cda": {"copies": 2}}}) == "cda x2"
    text = cli.describe_mitigation({"mitigation": {"identity_mask": {"token": "person"}, "ablate_heads": [[0, 1], [2, 3]]}})
    assert text == "identity mask 'person', ablate L0H1 L2H3"


def test_nontoxic_only_copies_only_clean_comments(terms):
    df = frame(["gay people", "muslim people", "dalit people", "hello"])
    df[LABELS] = 0
    df.loc[1, "insult"] = 1  # one toxic label is enough to skip the row
    out, stats = counterfactual_augment(df, terms, copies=2, seed=3, nontoxic_only=True)
    added = out.iloc[len(df):]
    assert {i.split("_cda")[0] for i in added["id"]} == {"r0", "r2"}
    assert stats["nontoxic_only"] is True and stats["rows_with_identity_toxic_skipped"] == 1
    assert stats["rows_with_identity"] == 2 and stats["rows_added"] == len(added) == 4
    assert (added[LABELS].to_numpy() == 0).all()
    assert out.iloc[: len(df)].equals(df)
    # Default behaviour unchanged: all three mentions are copied and the stats keys are the old ones.
    full, full_stats = counterfactual_augment(df, terms, copies=2, seed=3)
    assert full_stats["rows_with_identity"] == 3 and "nontoxic_only" not in full_stats
    # The clean rows get the same swaps as in full CDA only by chance; the toxic row is never copied.
    assert not any(i.startswith("r1_") for i in added["id"])
    with pytest.raises(ValueError):
        counterfactual_augment(df.drop(columns=["threat"]), terms, nontoxic_only=True)


def test_compare_runs_names_nontoxic_cda_and_base_model():
    spec = importlib.util.spec_from_file_location("compare_cli2", ROOT / "scripts" / "12_compare_runs.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cfg = {"mitigation": {"cda": {"copies": 2, "nontoxic_only": True}}, "config": {"model": {"name": "bert-base-uncased"}}}
    assert cli.describe_mitigation(cfg) == "cda x2 non-toxic only"
    assert cli.base_model(cfg) == "bert-base-uncased"
    assert cli.base_model({"frozen_probe": {"base": "roberta-base"}}) == "roberta-base (frozen)"
    assert cli.base_model({}) is None
