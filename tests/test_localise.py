"""Probing, activation patching and head ablation on a tiny random DistilBERT (no download)."""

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
from toxicity.localise import (  # noqa: E402
    INFERENCE_FILE,
    HeadAblation,
    head_shape,
    identity_pairs,
    layer_representations,
    patch_identity_positions,
    patch_positions,
    probe_layers,
    summarise_patching,
    term_span,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return make_tiny_classifier(tmp_path_factory.mktemp("tiny") / "model", template_words())


@pytest.fixture(scope="module")
def scorer(model_dir):
    from toxicity.scoring import TransformerScorer

    return TransformerScorer(str(model_dir), max_length=32, device="cpu")


@pytest.fixture(scope="module")
def templates():
    return make_templates()


def toxic_logit(scorer, texts):
    import torch

    enc = scorer.tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        return scorer.model(**enc).logits[:, 0].numpy()


def test_head_ablation_changes_output_and_is_removed(scorer):
    texts = ["i am a gay", "hug muslim"]
    before = toxic_logit(scorer, texts)
    assert head_shape(scorer.model) == (2, 2)
    with HeadAblation(scorer.model, []):
        assert toxic_logit(scorer, texts) == pytest.approx(before, abs=1e-6)
    with HeadAblation(scorer.model, [(1, 0)]):
        changed = toxic_logit(scorer, texts)
    assert not np.allclose(changed, before)
    assert toxic_logit(scorer, texts) == pytest.approx(before, abs=1e-6)
    with pytest.raises(ValueError):
        HeadAblation(scorer.model, [(2, 0)])


def test_ablating_a_head_equals_zeroing_its_context(scorer):
    """Ablation of head 1 in layer 0 equals feeding out_lin a context with that head's slice at zero."""
    import torch

    proj = scorer.model.distilbert.transformer.layer[0].attention.out_lin
    size = proj.in_features // 2
    seen = {}

    def spy(module, args):
        seen["x"] = args[0].detach().clone()

    with HeadAblation(scorer.model, [(0, 1)]):
        handle = proj.register_forward_pre_hook(spy)
        toxic_logit(scorer, ["i am a gay"])
        handle.remove()
    # The spy runs after the ablation hook (registered later), so it sees the zeroed slice.
    assert torch.all(seen["x"][..., size:] == 0) and torch.any(seen["x"][..., :size] != 0)


def test_layer_representations(scorer):
    texts = ["i am a gay", "hug uttar pradeshi"]
    spans = [(7, 10), (4, 18)]
    reps = layer_representations(scorer.model, scorer.tokenizer, texts, spans, batch_size=1, max_length=32)
    assert reps["identity"].shape == reps["cls"].shape == reps["mean"].shape == (3, 2, 32)
    import torch

    enc = scorer.tokenizer(texts[1], return_tensors="pt")
    with torch.no_grad():
        hs = scorer.model(**enc, output_hidden_states=True).hidden_states
    # "uttar pradeshi" is tokens 2 and 3; [CLS] is token 0; the mean skips [CLS] and [SEP].
    assert reps["identity"][2, 1] == pytest.approx(hs[2][0, 2:4].mean(0).numpy(), abs=1e-5)
    assert reps["cls"][1, 1] == pytest.approx(hs[1][0, 0].numpy(), abs=1e-5)
    assert reps["mean"][0, 1] == pytest.approx(hs[0][0, 1:4].mean(0).numpy(), abs=1e-5)
    assert reps["logit"] == pytest.approx(toxic_logit(scorer, texts), abs=1e-5)


def test_probing_runs_per_layer_and_pooling():
    rng = np.random.default_rng(0)
    n = 60
    y = np.repeat([0, 1], n // 2)
    reps = {p: rng.normal(size=(2, n, 4)) for p in ("identity", "cls", "mean")}
    reps["identity"][1, :, 0] += y * 5  # layer 1 identity pooling carries the label
    table = probe_layers(reps, {"task": y}, groups=np.arange(n) % 10, folds=5)
    assert len(table) == 2 * 3
    acc = table.set_index(["pooling", "layer"])["accuracy"]
    assert acc[("identity", 1)] > 0.95
    assert acc[("cls", 0)] < 0.8
    assert (table["majority_baseline"] == 0.5).all()
    single = probe_layers(reps, {"one_class": np.zeros(n, int)}, groups=np.arange(n), folds=5)
    assert single["accuracy"].isna().all()


def test_identity_pairs_share_frames(templates):
    pairs = identity_pairs(templates, n_per_set=100)
    assert set(pairs["term_set"]) == {"dixon", "india"}
    assert (pairs["toxicity"] == "nontoxic").all()
    assert len(pairs) == 4 * 6  # four harmless frames x six identity terms
    for r in pairs.itertuples():
        assert r.neutral_text == r.frame.replace("{IDENTITY}", "person")
        s, e = term_span(r.text, r.frame)
        assert r.text[s:e] == r.identity


def test_patching_layer_zero_recovers_and_last_layer_does_nothing(scorer, templates):
    pairs = identity_pairs(templates, n_per_set=100)
    per_pair = patch_identity_positions(scorer.model, scorer.tokenizer, pairs, batch_size=5, max_length=32)
    assert per_pair["identity_logit"].to_numpy() == pytest.approx(toxic_logit(scorer, pairs["text"].tolist()), abs=1e-5)
    assert per_pair["neutral_logit"].to_numpy() == pytest.approx(toxic_logit(scorer, pairs["neutral_text"].tolist()), abs=1e-5)
    single = per_pair["identity"] != "uttar pradeshi"
    # One-token terms: patching the embedding output makes the input identical to the neutral sentence.
    assert per_pair.loc[single, "patched_0"].to_numpy() == pytest.approx(per_pair.loc[single, "neutral_logit"].to_numpy(), abs=1e-5)
    # The classifier reads [CLS] after the last block, so patching the term there changes nothing.
    assert per_pair["patched_2"].to_numpy() == pytest.approx(per_pair["identity_logit"].to_numpy(), abs=1e-5)
    by_layer = summarise_patching(per_pair)
    overall = by_layer[by_layer["group"] == "all"].set_index("layer")
    assert overall.loc[2, "mean_drop"] == pytest.approx(0, abs=1e-5)
    assert set(by_layer["group"]) >= {"all", "dixon:religion", "india:caste"}


def test_patch_positions_roles(scorer, templates):
    pairs = identity_pairs(templates, n_per_set=100)
    table = patch_positions(scorer.model, scorer.tokenizer, pairs, batch_size=8, max_length=32)
    assert set(table["layer"]) == {0, 1, 2}
    assert {"cls", "identity", "sep"} <= set(table["role"])
    t = table.set_index(["layer", "role"])["mean_drop"]
    # Identical tokens and position embeddings: patching a shared position at layer 0 changes nothing.
    assert t[(0, "cls")] == pytest.approx(0, abs=1e-5)
    assert t[(2, "identity")] == pytest.approx(0, abs=1e-5)


def test_scorer_applies_inference_settings(model_dir, tmp_path):
    from toxicity.counterfactual import IdentityMasker
    from toxicity.explain_transformer import IntegratedGradients
    from toxicity.scoring import TransformerScorer

    masked_dir = tmp_path / "masked"
    masked_dir.mkdir()
    for f in model_dir.iterdir():
        (masked_dir / f.name).write_bytes(f.read_bytes())
    plain = TransformerScorer(str(model_dir), max_length=32, device="cpu")
    (masked_dir / INFERENCE_FILE).write_text(json.dumps({"identity_mask": IdentityMasker(["gay", "dalit"]).to_dict()}))
    masked = TransformerScorer(str(masked_dir), max_length=32, device="cpu")
    assert masked.predict_proba(["i am a Gay", "hug dalit"]) == pytest.approx(
        plain.predict_proba(["i am a person", "hug person"]), abs=1e-6)
    ig = IntegratedGradients(masked.model, masked.tokenizer, 32, n_steps=4, preprocess=masked.transform_text)
    assert ig.explain("i am a gay")["toxic"]["text"] == "i am a person"

    (masked_dir / INFERENCE_FILE).write_text(json.dumps({"ablate_heads": [[0, 0], [1, 1]]}))
    ablated = TransformerScorer(str(masked_dir), max_length=32, device="cpu")
    with HeadAblation(plain.model, [(0, 0), (1, 1)]):
        expected = plain.predict_proba(["i am a gay"])
    assert ablated.predict_proba(["i am a gay"]) == pytest.approx(expected, abs=1e-6)
    assert not np.allclose(ablated.predict_proba(["i am a gay"]), plain.predict_proba(["i am a gay"]))


@pytest.mark.slow
def test_cli_smoke_run(tmp_path, model_dir, monkeypatch, comments):
    spec = importlib.util.spec_from_file_location("localise_cli", ROOT / "scripts" / "18_bias_localisation.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    run = tmp_path / "runs" / "tiny"
    run.mkdir(parents=True)
    model = run / "model"
    model.mkdir()
    for f in model_dir.iterdir():
        (model / f.name).write_bytes(f.read_bytes())
    (run / "thresholds.json").write_text(json.dumps({l: 0.5 for l in LABELS}))
    (run / "run_config.json").write_text(json.dumps({"config": {"seed": 1}, "mitigation": {"identity_weight": 1.0}}))
    make_templates(tmp_path / "templates.csv")
    comments.iloc[:60].to_csv(tmp_path / "val.csv", index=False)
    comments.iloc[60:100].to_csv(tmp_path / "test.csv", index=False)

    out = tmp_path / "reports" / "localise" / "tiny"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "18", "--model", str(model), "--thresholds", str(run / "thresholds.json"), "--out", str(out),
        "--templates", "templates.csv", "--eval-data", "val.csv", "--val", "val.csv", "--test", "test.csv",
        "--probe-n", "24", "--probe-folds", "3", "--patch-n", "50", "--position-n", "10", "--ablation-templates", "20",
        "--eval-rows", "40", "--top-k", "1", "2", "--max-f1-drop", "1.0", "--device", "cpu", "--max-length", "32",
        "--full-max-length", "32",
    ])
    cli.main()

    for name in ["probing.csv", "fig_probing.png", "patching_pairs.csv", "patching_by_layer.csv",
                 "patching_by_identity.csv", "fig_patching_heatmap.png", "patching_by_position.csv",
                 "fig_patching_positions.png", "head_ablation.csv", "fig_head_ablation.png", "topk_ablation.csv",
                 "summary.json"]:
        assert (out / name).exists(), name
    probing = pd.read_csv(out / "probing.csv")
    assert set(probing["task"]) == {"identity_vs_neutral", "model_toxic"} and set(probing["layer"]) == {0, 1, 2}
    heads = pd.read_csv(out / "head_ablation.csv")
    assert len(heads) == 4 and heads["rank"].tolist() == [1, 2, 3, 4]
    assert heads["bias_reduction"].is_monotonic_decreasing
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["ablation"]["top_heads"]) == 2
    ablated = tmp_path / "runs" / "tiny_ablate_top2"
    for name in ["val_predictions.csv", "test_predictions.csv", "thresholds.json", "test_metrics_tuned.csv",
                 "run_config.json", "model/inference.json"]:
        assert (ablated / name).exists(), name
    assert (tmp_path / "reports" / "bias" / "tiny_ablate_top2" / "summary.json").exists()
    config = json.loads((ablated / "run_config.json").read_text())
    assert config["mitigation"]["ablate_heads"] == sorted(summary["ablation"]["top_heads"])
    assert config["config"]["seed"] == 1
