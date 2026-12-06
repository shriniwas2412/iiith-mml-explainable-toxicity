"""Localisation tools on tiny random BERT and RoBERTa classifiers (no download).

The same checks as test_localise.py, run through `EncoderAdapter` for the BERT layout
(`encoder.layer`, `attention.output.dense`) and a byte-level BPE tokenizer with trimmed
offsets (RoBERTa), so the identity-term spans are found the same way as for DistilBERT.
"""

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
    EncoderAdapter,
    HeadAblation,
    head_shape,
    identity_pairs,
    layer_representations,
    patch_identity_positions,
    patch_positions,
    summarise_patching,
    term_span,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ["bert", "roberta"]


@pytest.fixture(scope="module", params=ARCHS)
def arch_dir(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param) / "model"
    return request.param, make_tiny_classifier(folder, template_words(), n_layers=3, n_heads=4, arch=request.param)


@pytest.fixture(scope="module")
def scorer(arch_dir):
    from toxicity.scoring import TransformerScorer

    return TransformerScorer(str(arch_dir[1]), max_length=32, device="cpu")


def toxic_logit(scorer, texts):
    import torch

    enc = scorer.tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        return scorer.model(**enc).logits[:, 0].numpy()


@pytest.mark.parametrize("arch", ["distilbert", "bert", "roberta"])
def test_adapter_finds_the_parts(arch, tmp_path):
    from torch import nn
    from transformers import AutoModelForSequenceClassification

    folder = make_tiny_classifier(tmp_path / arch, template_words(), n_layers=3, n_heads=4, arch=arch)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    adapter = EncoderAdapter(model)
    assert (adapter.n_layers, adapter.n_heads) == (3, 4) == head_shape(model)
    assert adapter.model_type == arch
    assert len(adapter.blocks) == 3 and adapter.layer_module(0) is adapter.embeddings
    assert adapter.layer_module(3) is adapter.blocks[2]
    proj = adapter.attention_output(1)
    assert isinstance(proj, nn.Linear) and proj.in_features == 32
    expected = {"distilbert": "out_lin", "bert": "dense", "roberta": "dense"}[arch]
    assert [n for n, m in adapter.blocks[1].named_modules() if m is proj][0].endswith(expected)


def test_adapter_rejects_unknown_models():
    from torch import nn

    class Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = nn.Linear(2, 2)
            self.config = type("C", (), {"model_type": "mystery"})()

    with pytest.raises(ValueError, match="Unsupported architecture"):
        EncoderAdapter(Plain())


def test_head_ablation_zeroes_one_slice_and_is_removed(scorer):
    import torch

    texts = ["i am a gay", "hug muslim"]
    before = toxic_logit(scorer, texts)
    proj = EncoderAdapter(scorer.model).attention_output(0)
    size = proj.in_features // 4
    seen = {}

    def spy(module, args):
        seen["x"] = args[0].detach().clone()

    with HeadAblation(scorer.model, [(0, 2)]):
        handle = proj.register_forward_pre_hook(spy)
        changed = toxic_logit(scorer, texts)
        handle.remove()
    x = seen["x"]
    assert torch.all(x[..., 2 * size : 3 * size] == 0)
    assert torch.any(x[..., :size] != 0) and torch.any(x[..., 3 * size :] != 0)
    assert not np.allclose(changed, before)
    assert toxic_logit(scorer, texts) == pytest.approx(before, abs=1e-6)
    with pytest.raises(ValueError):
        HeadAblation(scorer.model, [(3, 0)])
    with pytest.raises(ValueError):
        HeadAblation(scorer.model, [(0, 4)])


def test_layer_representations_pick_the_term_tokens(scorer):
    import torch

    texts = ["i am a gay", "hug uttar pradeshi"]
    spans = [(7, 10), (4, 18)]
    reps = layer_representations(scorer.model, scorer.tokenizer, texts, spans, batch_size=2, max_length=32)
    assert reps["identity"].shape == reps["cls"].shape == reps["mean"].shape == (4, 2, 32)
    enc = scorer.tokenizer(texts[1], return_offsets_mapping=True)
    term = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < 18 and e > 4]
    assert term == [2, 3]  # "uttar", "pradeshi" (offsets of byte-level tokens exclude the space)
    with torch.no_grad():
        hs = scorer.model(**scorer.tokenizer(texts[1], return_tensors="pt"), output_hidden_states=True).hidden_states
    assert reps["identity"][2, 1] == pytest.approx(hs[2][0, 2:4].mean(0).numpy(), abs=1e-5)
    assert reps["cls"][3, 1] == pytest.approx(hs[3][0, 0].numpy(), abs=1e-5)
    assert reps["logit"] == pytest.approx(toxic_logit(scorer, texts), abs=1e-5)


def test_patching_first_and_last_layer(scorer):
    pairs = identity_pairs(make_templates(), n_per_set=100)
    for r in pairs.itertuples():
        s, e = term_span(r.text, r.frame)
        assert r.text[s:e] == r.identity
    per_pair = patch_identity_positions(scorer.model, scorer.tokenizer, pairs, batch_size=7, max_length=32)
    assert per_pair["identity_logit"].to_numpy() == pytest.approx(toxic_logit(scorer, pairs["text"].tolist()), abs=1e-5)
    single = [len(scorer.tokenizer(t, add_special_tokens=False)["input_ids"]) ==
              len(scorer.tokenizer(n, add_special_tokens=False)["input_ids"])
              and r != "uttar pradeshi" for t, n, r in zip(pairs["text"], pairs["neutral_text"], pairs["identity"])]
    single = np.array(single)
    assert single.sum() >= 12
    # Same length and one token for the term: patching the embedding output gives the neutral sentence.
    assert per_pair.loc[single, "patched_0"].to_numpy() == pytest.approx(
        per_pair.loc[single, "neutral_logit"].to_numpy(), abs=1e-4)
    # The head reads position 0 after the last block, so patching the term there changes nothing.
    assert per_pair["patched_3"].to_numpy() == pytest.approx(per_pair["identity_logit"].to_numpy(), abs=1e-5)
    overall = summarise_patching(per_pair).query("group == 'all'").set_index("layer")
    assert list(overall.index) == [0, 1, 2, 3]
    assert overall.loc[3, "mean_drop"] == pytest.approx(0, abs=1e-5)


def test_patch_positions_runs(scorer):
    table = patch_positions(scorer.model, scorer.tokenizer, identity_pairs(make_templates(), n_per_set=100),
                            batch_size=8, max_length=32)
    assert set(table["layer"]) == {0, 1, 2, 3}
    t = table.set_index(["layer", "role"])["mean_drop"]
    assert t[(0, "cls")] == pytest.approx(0, abs=1e-5)
    assert t[(3, "identity")] == pytest.approx(0, abs=1e-5)


def test_scorer_applies_saved_ablation(arch_dir, tmp_path):
    from toxicity.scoring import TransformerScorer

    _, src = arch_dir
    dst = tmp_path / "ablated"
    dst.mkdir()
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    (dst / INFERENCE_FILE).write_text(json.dumps({"ablate_heads": [[0, 1], [2, 3]]}))
    plain = TransformerScorer(str(src), max_length=32, device="cpu")
    ablated = TransformerScorer(str(dst), max_length=32, device="cpu")
    with HeadAblation(plain.model, [(0, 1), (2, 3)]):
        expected = plain.predict_proba(["i am a gay", "kill dalit"])
    assert ablated.predict_proba(["i am a gay", "kill dalit"]) == pytest.approx(expected, abs=1e-6)


def test_integrated_gradients_completeness(scorer):
    from toxicity.explain_transformer import IntegratedGradients

    ig = IntegratedGradients(scorer.model, scorer.tokenizer, 32, n_steps=64)
    res = ig.explain("you are a kind uttar pradeshi")["toxic"]
    assert res["words"][-2:] == ["uttar", "pradeshi"]
    assert abs(res["delta"]) < 0.05 * max(1e-3, abs(res["logit"] - res["baseline_logit"])) + 1e-3


def test_frozen_probe_on_other_encoders(arch_dir, comments, tmp_path):
    from transformers import AutoModel, AutoTokenizer

    from toxicity.frozen import build_classifier, fit_probe, pooled_features

    _, src = arch_dir
    tok = AutoTokenizer.from_pretrained(src)
    enc = AutoModel.from_pretrained(src)
    texts = make_templates()["text"].tolist()
    X = pooled_features(enc, tok, texts, "mean", batch_size=8, max_length=32)
    assert X.shape == (len(texts), 32)
    Y = np.zeros((len(texts), len(LABELS)), dtype=int)
    Y[: len(texts) // 2, 0] = 1
    clf = build_classifier(enc, fit_probe(X, Y), "mean")
    from toxicity.scoring import predict_proba_transformer

    assert predict_proba_transformer(clf, tok, texts[:5], 4, 32).shape == (5, len(LABELS))


@pytest.mark.slow
@pytest.mark.parametrize("arch", ARCHS)
def test_cli_on_bert_family_with_applied_heads(arch, tmp_path, monkeypatch, comments):
    spec = importlib.util.spec_from_file_location("localise_cli_arch", ROOT / "scripts" / "18_bias_localisation.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.parse_heads(["L4H5", "3:9,L0h1"]) == [[4, 5], [3, 9], [0, 1]]
    with pytest.raises(ValueError):
        cli.parse_heads(["layer4"])

    words = set(template_words()) | {w for t in comments["comment_text"] for w in t.lower().split()}
    run = tmp_path / "runs" / f"tiny_{arch}"
    make_tiny_classifier(run / "model", words, n_layers=2, n_heads=2, arch=arch)
    (run / "thresholds.json").write_text(json.dumps({l: 0.5 for l in LABELS}))
    (run / "run_config.json").write_text(json.dumps({"config": {"seed": 7, "model": {"name": f"{arch}-tiny"}},
                                                     "mitigation": {"identity_weight": 1.0}}))
    make_templates(tmp_path / "templates.csv")
    comments.iloc[:60].to_csv(tmp_path / "val.csv", index=False)
    comments.iloc[60:100].to_csv(tmp_path / "test.csv", index=False)
    out = tmp_path / "reports" / "localise" / run.name
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "18", "--model", str(run / "model"), "--thresholds", str(run / "thresholds.json"), "--out", str(out),
        "--templates", "templates.csv", "--eval-data", "val.csv", "--val", "val.csv", "--test", "test.csv",
        "--probe-n", "24", "--probe-folds", "3", "--patch-n", "50", "--position-n", "10", "--ablation-templates", "20",
        "--eval-rows", "40", "--top-k", "1", "--max-f1-drop", "1.0", "--device", "cpu", "--max-length", "32",
        "--full-max-length", "32", "--apply-heads", "L1H0", "L0H1", "--apply-tag", "s42top2",
    ])
    cli.main()

    summary = json.loads((out / "summary.json").read_text())
    assert (summary["layers"], summary["heads"]) == (2, 2)
    assert len(pd.read_csv(out / "head_ablation.csv")) == 4
    assert summary["applied_heads"]["heads"] == [[1, 0], [0, 1]]
    applied = tmp_path / "runs" / f"tiny_{arch}_ablate_s42top2"
    for name in ["val_predictions.csv", "test_predictions.csv", "thresholds.json", "model/inference.json"]:
        assert (applied / name).exists(), name
    config = json.loads((applied / "run_config.json").read_text())
    assert config["mitigation"]["ablate_heads"] == [[0, 1], [1, 0]]
    assert config["mitigation"]["ablation_selected_on"] == "given heads (s42top2)"
    assert config["config"]["seed"] == 7
    assert (tmp_path / "reports" / "bias" / f"tiny_{arch}_ablate_s42top2" / "summary.json").exists()
    assert (tmp_path / "runs" / f"tiny_{arch}_ablate_top1" / "test_predictions.csv").exists()
