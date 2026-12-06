"""ERASER comprehensiveness and sufficiency (unit tests need no torch; the CLI test does)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from toxicity import LABELS
from toxicity.faithfulness import (
    delete_spans,
    erasure_scores,
    keep_spans,
    rationale_size,
    summarise,
    top_spans,
    word_spans,
)

ROOT = Path(__file__).resolve().parents[1]


def bad_share(texts):
    """A toy model: probability = share of words that are 'bad'."""
    out = []
    for t in texts:
        words = t.split()
        out.append(sum(w == "bad" for w in words) / len(words) if words else 0.0)
    return np.array(out)


def test_span_helpers():
    text = "you are bad, really bad"
    spans = word_spans(text)
    assert [text[s:e] for s, e in spans] == ["you", "are", "bad", "really", "bad"]
    assert delete_spans(text, [spans[2], spans[4]]) == "you are , really"
    assert keep_spans(text, [spans[4], spans[0]]) == "you bad"
    assert top_spans(spans, [0, 1, 5, 0, 5], 2) == [spans[2], spans[4]]
    assert [rationale_size(n, 10) for n in (0, 1, 9, 10, 11)] == [0, 1, 1, 1, 2]
    assert rationale_size(4, 50) == 2 and rationale_size(3, 100) == 3


def test_good_ranking_beats_reversed():
    texts = ["bad bad good fine okay", "bad nice nice nice nice nice nice nice nice nice"]
    spans = [word_spans(t) for t in texts]
    good = [[1.0 if t[s:e] == "bad" else 0.0 for s, e in sp] for t, sp in zip(texts, spans)]
    reverse = [[-v for v in g] for g in good]
    a = erasure_scores(texts, spans, good, bad_share, (10, 20, 50), "good")
    b = erasure_scores(texts, spans, reverse, bad_share, (10, 20, 50), "reverse")
    assert len(a) == 6 and set(a["pct"]) == {10, 20, 50}
    assert a["p_full"].tolist()[:3] == pytest.approx([0.4] * 3)
    row = a[(a["text_index"] == 0) & (a["pct"] == 20)].iloc[0]
    assert row["n_rationale"] == 1 and row["p_deleted"] == pytest.approx(0.25) and row["p_rationale_only"] == 1.0
    assert a["comprehensiveness"].mean() > b["comprehensiveness"].mean()
    assert a["sufficiency"].mean() < b["sufficiency"].mean()
    summary = summarise(pd.concat([a, b]))
    assert set(summary["pct"]) == {"10", "20", "50", "aopc"}
    aopc = summary[summary["pct"] == "aopc"].set_index("method")
    assert aopc.loc["good", "comprehensiveness"] == pytest.approx(a["comprehensiveness"].mean())
    assert aopc.loc["good", "n"] == 2


def test_mismatched_scores_raise():
    with pytest.raises(ValueError):
        erasure_scores(["a b"], [[(0, 1), (2, 3)]], [[1.0]], bad_share)


@pytest.mark.slow
def test_cli_smoke_run(tmp_path, monkeypatch, comments):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import joblib

    from tiny_hf import make_tiny_classifier
    from toxicity.baseline import build_baseline

    words = {w for t in comments["comment_text"] for w in t.lower().split()}
    model = make_tiny_classifier(tmp_path / "model", words)
    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    (run / "thresholds.json").write_text(json.dumps({l: 0.0 for l in LABELS}))  # flag everything
    test = comments.iloc[:40]
    test.to_csv(tmp_path / "test.csv", index=False)
    preds = test[["id"]].assign(**{f"prob_{l}": 0.5 for l in LABELS})
    preds.to_csv(run / "test_predictions.csv", index=False)
    linear = build_baseline(seed=0, word_max_features=500, char_max_features=500, use_char=False, min_df=1,
                            C=1.0, class_weight="balanced")
    linear.fit(comments["comment_text"], comments[LABELS].to_numpy())
    joblib.dump(linear, tmp_path / "linear.joblib")

    spec = importlib.util.spec_from_file_location("faith_cli", ROOT / "scripts" / "19_faithfulness.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    out = tmp_path / "reports" / "tiny"
    monkeypatch.setattr(sys, "argv", [
        "19", "--model", str(model), "--thresholds", str(run / "thresholds.json"), "--out", str(out),
        "--test", str(tmp_path / "test.csv"), "--linear", str(tmp_path / "linear.joblib"),
        "--n", "6", "--steps", "8", "--max-length", "32", "--device", "cpu",
    ])
    cli.main()
    for name in ["faithfulness_per_comment.csv", "faithfulness_summary.csv", "fig_faithfulness.png", "summary.json"]:
        assert (out / name).exists(), name
    per = pd.read_csv(out / "faithfulness_per_comment.csv")
    assert set(per["method"]) == {"ig", "random", "linear_on_transformer", "linear", "linear_random"}
    assert len(per) == 5 * 6 * 3
    assert np.allclose(per["comprehensiveness"], per["p_full"] - per["p_deleted"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_comments"] == 6 and set(summary["aopc"]) == set(per["method"])
