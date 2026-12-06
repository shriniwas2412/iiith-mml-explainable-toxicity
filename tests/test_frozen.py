"""Frozen encoder + linear probe, and the frozen-vs-fine-tuned script, on a tiny random DistilBERT."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_hf import make_templates, make_tiny_classifier, template_words  # noqa: E402
from toxicity import LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory):
    from conftest import make_comments

    words = set(template_words()) | {w for t in make_comments(840)["comment_text"] for w in t.lower().split()}
    return make_tiny_classifier(tmp_path_factory.mktemp("tiny") / "base", words)


def test_probe_module_matches_sklearn_math_and_reloads(base_dir, comments, tmp_path):
    from transformers import AutoModel, AutoTokenizer

    from toxicity.explain_transformer import IntegratedGradients
    from toxicity.frozen import build_classifier, fit_probe, pooled_features, save_frozen_probe
    from toxicity.scoring import load_scorer, predict_proba_transformer

    tok = AutoTokenizer.from_pretrained(base_dir)
    enc = AutoModel.from_pretrained(base_dir)
    texts = comments["comment_text"].tolist()[:200]
    X = pooled_features(enc, tok, texts, "mean", batch_size=32, max_length=32)
    assert X.shape == (200, 32)
    probe = fit_probe(X, comments[LABELS].to_numpy()[:200], C=1.0)
    model = build_classifier(enc, probe, "mean")
    expected = 1 / (1 + np.exp(-(((X - probe["mean"]) / probe["scale"]) @ probe["weight"].T + probe["bias"])))
    got = predict_proba_transformer(model, tok, texts, batch_size=16, max_length=32)
    assert got == pytest.approx(expected, abs=1e-4)
    assert not any(p.requires_grad for p in model.parameters())

    save_frozen_probe(tmp_path / "frozen", enc, tok, probe, {"pooling": "mean"})
    scorer = load_scorer(f"frozen:{tmp_path / 'frozen'}", device="cpu")
    assert scorer.predict_proba(texts[:20]) == pytest.approx(got[:20], abs=1e-5)

    r = IntegratedGradients(scorer.model, scorer.tokenizer, 32, n_steps=100).explain("i am a gay")["toxic"]
    assert r["token_attribution"].sum() == pytest.approx(r["logit"] - r["baseline_logit"], abs=2e-2)


@pytest.mark.slow
def test_cli_smoke_run(tmp_path, base_dir, comments, monkeypatch):
    spec = importlib.util.spec_from_file_location("frozen_cli", ROOT / "scripts" / "20_frozen_vs_finetuned.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.chdir(tmp_path)
    data = comments.copy()
    data.loc[data.index % 5 == 0, "comment_text"] += " gay"
    data.iloc[:500].to_csv("train.csv", index=False)
    data.iloc[500:700].to_csv("val.csv", index=False)
    data.iloc[700:].to_csv("test.csv", index=False)
    make_templates(tmp_path / "templates.csv")
    Path("ft.json").write_text(json.dumps({l: 0.5 for l in LABELS}))
    monkeypatch.setattr(sys, "argv", [
        "20", "--finetuned", str(base_dir), "--finetuned-thresholds", "ft.json", "--out", "reports/fz",
        "--run-out", "runs/frozen", "--base", str(base_dir), "--train", "train.csv", "--val", "val.csv",
        "--test", "test.csv", "--templates", "templates.csv", "--per-set", "6", "--steps", "8",
        "--max-length", "32", "--batch-size", "32", "--device", "cpu",
    ])
    cli.main()
    run = tmp_path / "runs" / "frozen"
    for name in ["model/probe.pt", "model/frozen_probe.json", "val_predictions.csv", "test_predictions.csv",
                 "thresholds.json", "test_metrics_tuned.csv", "test_metrics_flat.csv", "run_config.json"]:
        assert (run / name).exists(), name
    out = tmp_path / "reports" / "fz"
    for name in ["identity_term_table.csv", "india_term_table.csv", "fig_frozen_vs_finetuned.png", "summary.json"]:
        assert (out / name).exists(), name
    table = pd.read_csv(out / "identity_term_table.csv")
    assert len(table) == 7  # six identity terms and "person"
    gay = table[table["identity"] == "gay"].iloc[0]
    assert gay["train_mentions"] == 100 and 0 <= gay["frozen_fpr"] <= 1
    assert {"finetuned_attribution", "frozen_attribution", "train_toxic_rate"} <= set(table.columns)
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["fpr_by_term_set"]) == {"dixon", "india", "neutral"}
    # Second call reuses the fitted probe.
    cli.main()


@pytest.mark.slow
@pytest.mark.parametrize("arch", ["bert", "roberta"])
def test_cli_with_bert_family_encoders(arch, tmp_path, comments, monkeypatch):
    """Script 20 with --base pointing at a BERT or RoBERTa encoder (as for bert-base-uncased / roberta-base)."""
    spec = importlib.util.spec_from_file_location(f"frozen_cli_{arch}", ROOT / "scripts" / "20_frozen_vs_finetuned.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.chdir(tmp_path)
    words = set(template_words()) | {w for t in comments["comment_text"] for w in t.lower().split()}
    base = make_tiny_classifier(tmp_path / arch, words, arch=arch)
    data = comments.copy()
    data.loc[data.index % 5 == 0, "comment_text"] += " gay"
    data.iloc[:500].to_csv("train.csv", index=False)
    data.iloc[500:700].to_csv("val.csv", index=False)
    data.iloc[700:].to_csv("test.csv", index=False)
    make_templates(tmp_path / "templates.csv")
    Path("ft.json").write_text(json.dumps({l: 0.5 for l in LABELS}))
    monkeypatch.setattr(sys, "argv", [
        "20", "--finetuned", str(base), "--finetuned-thresholds", "ft.json", "--out", "reports/fz",
        "--run-out", f"runs/{arch}_frozen", "--base", str(base), "--train", "train.csv", "--val", "val.csv",
        "--test", "test.csv", "--templates", "templates.csv", "--per-set", "6", "--steps", "8",
        "--max-length", "32", "--batch-size", "32", "--device", "cpu",
    ])
    cli.main()
    config = json.loads((tmp_path / "runs" / f"{arch}_frozen" / "run_config.json").read_text())
    assert config["frozen_probe"]["base"] == str(base)
    table = pd.read_csv(tmp_path / "reports" / "fz" / "identity_term_table.csv")
    assert len(table) == 7 and table["frozen_attribution"].notna().all()
