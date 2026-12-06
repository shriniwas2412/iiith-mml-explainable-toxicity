"""05_train_transformer.py with --cda and --identity-mask on a tiny random DistilBERT (no download)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_hf import make_tiny_classifier  # noqa: E402
from toxicity import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def run_05(argv, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_cli", ROOT / "scripts" / "05_train_transformer.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(sys, "argv", ["05", *map(str, argv)])
    cli.main()


@pytest.fixture
def setup(tmp_path, comments, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = comments.copy()
    data.loc[data.index % 4 == 0, "comment_text"] = "the gay muslim " + data["comment_text"]
    words = {w for t in data["comment_text"] for w in t.lower().split()} | {"lesbian", "hindu", "person", "bisexual"}
    model = make_tiny_classifier(tmp_path / "base", words, n_layers=1)
    data.iloc[:400].to_csv("train.csv", index=False)
    data.iloc[400:600].to_csv("val.csv", index=False)
    data.iloc[600:].to_csv("test.csv", index=False)
    cfg = load_config()
    cfg["model"]["max_length"] = 32
    cfg["train"].update(epochs=1, batch_size=32, eval_batch_size=64, lr=1e-3)
    Path("cfg.yaml").write_text(yaml.safe_dump(cfg))
    return model


def test_cda_run_records_the_augmentation(setup, tmp_path, monkeypatch):
    run_05(["--config", "cfg.yaml", "--model", setup, "--train", "train.csv", "--val", "val.csv", "--test", "test.csv",
            "--out", "runs/cda", "--device", "cpu", "--cda", "--cda-copies", "2", "--term-sets", "dixon"], monkeypatch)
    config = json.loads((tmp_path / "runs/cda/run_config.json").read_text())
    cda = config["mitigation"]["cda"]
    assert cda["rows_with_identity"] == 100 and cda["rows_added"] == 200
    assert config["train_rows"] == 600
    assert not (tmp_path / "runs/cda/model/inference.json").exists()
    assert (tmp_path / "runs/cda/test_predictions.csv").exists()


def test_identity_mask_run_masks_at_inference(setup, tmp_path, monkeypatch):
    from toxicity.scoring import TransformerScorer

    run_05(["--config", "cfg.yaml", "--model", setup, "--train", "train.csv", "--val", "val.csv", "--test", "test.csv",
            "--out", "runs/mask", "--device", "cpu", "--identity-mask", "--term-sets", "dixon"], monkeypatch)
    config = json.loads((tmp_path / "runs/mask/run_config.json").read_text())
    assert config["mitigation"]["identity_mask"]["rows_masked"]["train"] == 100
    inference = json.loads((tmp_path / "runs/mask/model/inference.json").read_text())
    assert inference["identity_mask"]["token"] == "person" and "gay" in inference["identity_mask"]["patterns"]
    scorer = TransformerScorer(str(tmp_path / "runs/mask/model"), max_length=32, device="cpu")
    assert scorer.predict_proba(["the gay muslim"]) == pytest.approx(scorer.predict_proba(["the person person"]), abs=1e-6)


def test_cda_nontoxic_only_on_a_tiny_bert(tmp_path, comments, monkeypatch):
    """--cda-nontoxic-only implies --cda, copies only clean comments, and trains a BERT-layout model."""
    from tiny_hf import make_tiny_classifier as make

    monkeypatch.chdir(tmp_path)
    data = comments.copy()
    data.loc[data.index % 4 == 0, "comment_text"] = "the gay muslim " + data["comment_text"]
    words = {w for t in data["comment_text"] for w in t.lower().split()} | {"lesbian", "hindu", "person", "bisexual"}
    model = make(tmp_path / "bert", words, n_layers=1, arch="bert")
    data.iloc[:400].to_csv("train.csv", index=False)
    data.iloc[400:600].to_csv("val.csv", index=False)
    data.iloc[600:].to_csv("test.csv", index=False)
    cfg = load_config()
    cfg["model"]["max_length"] = 32
    cfg["train"].update(epochs=1, batch_size=32, eval_batch_size=64, lr=1e-3)
    Path("cfg.yaml").write_text(yaml.safe_dump(cfg))
    train = data.iloc[:400]
    mentions = train["comment_text"].str.startswith("the gay muslim")
    from toxicity import LABELS

    clean = mentions & (train[LABELS].sum(axis=1) == 0)
    run_05(["--config", "cfg.yaml", "--model", model, "--train", "train.csv", "--val", "val.csv", "--test", "test.csv",
            "--out", "runs/cdant", "--device", "cpu", "--cda-nontoxic-only", "--term-sets", "dixon"], monkeypatch)
    config = json.loads((tmp_path / "runs/cdant/run_config.json").read_text())
    cda = config["mitigation"]["cda"]
    assert cda["nontoxic_only"] is True
    assert cda["rows_with_identity"] == int(clean.sum()) and cda["rows_added"] == 2 * int(clean.sum())
    assert cda["rows_with_identity_toxic_skipped"] == int((mentions & ~clean).sum()) > 0
    assert config["train_rows"] == 400 + 2 * int(clean.sum())
    assert config["config"]["model"]["name"] == str(model)
    assert (tmp_path / "runs/cdant/test_predictions.csv").exists()
