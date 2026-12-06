"""Does identity bias come from pre-training or from fine-tuning? Frozen encoder + linear probe vs the fine-tuned model.

1. Frozen run (skipped if --run-out/model already holds one, unless --refit): the pre-trained
   encoder (--base, never trained) is pooled (--pooling) and a logistic regression per label
   (standardised features, class_weight balanced, --C) is fitted on --train. The result is saved as
   a normal run folder: <run-out>/model (scorer spec frozen:<run-out>/model), val/test predictions,
   thresholds.json and the test metric tables of 06_tune_thresholds.py, and run_config.json, so
   09_bias_audit.py and 12_compare_runs.py work on it. Features are extracted in fp16 on CUDA.
2. Comparison, written to --out (e.g. reports/frozen_vs_finetuned/<run_name>):
   identity_term_table.csv  one row per identity term (Dixon, Indian and the neutral "person"):
       train_mentions, train_toxic_rate, train_identity_hate_rate (comments in --train mentioning the
       term, and the share of those labelled toxic / identity_hate), and for each model
       (finetuned_*, frozen_*): fpr (harmless templates flagged at the model's tuned toxic cutoff),
       mean_prob (mean toxic probability on them) and attribution (mean Integrated Gradients
       attribution of the term to the toxic logit over --per-set sampled harmless templates per term set).
   india_term_table.csv     the Indian rows, sorted by the fine-tuned FPR.
   fig_frozen_vs_finetuned.png  FPR of every term under both models, and the Indian terms side by side.
   summary.json             FPR per term set and model, Spearman correlations of FPR with the
       training toxic rate and mention count, and the mean IG completeness error.

    python scripts/20_frozen_vs_finetuned.py --finetuned runs/distilbert_wbce_30k_s42/model \
        --finetuned-thresholds runs/distilbert_wbce_30k_s42/thresholds.json \
        --train data/processed/train_subset_30000.csv --run-out runs/distilbert_frozen_probe_30k \
        --out reports/frozen_vs_finetuned/distilbert_wbce_30k_s42
    python scripts/09_bias_audit.py --model frozen:runs/distilbert_frozen_probe_30k/model \
        --thresholds runs/distilbert_frozen_probe_30k/thresholds.json --out reports/bias/distilbert_frozen_probe_30k
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from toxicity import LABELS, load_config
from toxicity.config import TEXT_COL
from toxicity.data import read_split
from toxicity.explain import mask_text
from toxicity.explain_transformer import IntegratedGradients, span_attribution
from toxicity.frozen import SETTINGS_FILE, fit_probe, pooled_features, save_frozen_probe
from toxicity.lexicon import load_identity_terms, mention_matrix
from toxicity.localise import sample_per_identity, term_span
from toxicity.metrics import evaluate, tune_thresholds
from toxicity.plots import MUTED, SERIES, plt, save, style
from toxicity.predictions import save_predictions
from toxicity.scoring import FrozenProbeScorer, TransformerScorer

KEY = ["term_set", "axis", "identity"]
TOXIC = LABELS.index("toxic")


def build_frozen_run(args) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from toxicity.scoring import pick_device

    run = Path(args.run_out)
    t0 = time.time()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    encoder = AutoModel.from_pretrained(args.base).to(pick_device(args.device))
    splits = {name: read_split(path) for name, path in (("train", args.train), ("val", args.val), ("test", args.test))}
    feats = {}
    for name, df in splits.items():
        feats[name] = pooled_features(encoder, tokenizer, df[TEXT_COL].tolist(), args.pooling, args.batch_size, args.max_length)
        print(f"  {name}: {feats[name].shape} features ({time.time() - t0:.0f}s)", flush=True)
    probe = fit_probe(feats["train"], splits["train"][LABELS].to_numpy(), args.C, seed=args.seed)
    print(f"  probe fitted ({time.time() - t0:.0f}s)")
    settings = {"base": args.base, "pooling": args.pooling, "C": args.C, "class_weight": "balanced",
                "train": str(args.train), "train_rows": len(splits["train"])}
    save_frozen_probe(run / "model", encoder.cpu(), tokenizer, probe, settings)

    def proba(X):
        z = (X - probe["mean"]) / probe["scale"]
        return 1 / (1 + np.exp(-(z @ probe["weight"].T + probe["bias"])))

    probs = {name: proba(feats[name]) for name in ("val", "test")}
    for name in ("val", "test"):
        save_predictions(run / f"{name}_predictions.csv", splits[name], probs[name])
    thresholds = tune_thresholds(splits["val"][LABELS].to_numpy(), probs["val"])
    (run / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    y_test = splits["test"][LABELS].to_numpy()
    evaluate(y_test, probs["test"], 0.5).to_csv(run / "test_metrics_flat.csv")
    tuned = evaluate(y_test, probs["test"], thresholds)
    tuned.to_csv(run / "test_metrics_tuned.csv")
    cfg = load_config(args.config)
    cfg["seed"] = args.seed
    cfg["model"]["name"] = args.base
    (run / "run_config.json").write_text(json.dumps({
        "config": cfg, "frozen_probe": settings, "train_rows": len(splits["train"]),
        "mitigation": {"identity_weight": 1.0, "cda": None, "identity_mask": None}, "torch": torch.__version__,
        "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"Frozen probe test macro F1 (tuned) {tuned.loc['macro', 'f1']:.4f}, "
          f"macro ROC-AUC {tuned.loc['macro', 'roc_auc']:.4f}. Saved to {run}/")


def template_scores(scorer, harmless: pd.DataFrame, cutoff: float, prefix: str) -> pd.DataFrame:
    prob = scorer.predict_proba(harmless["text"].tolist())[:, TOXIC]
    df = harmless[KEY].assign(prob=prob, flag=prob >= cutoff)
    return df.groupby(KEY, as_index=False).agg(**{f"{prefix}_fpr": ("flag", "mean"), f"{prefix}_mean_prob": ("prob", "mean"),
                                                  f"{prefix}_n_templates": ("prob", "size")})


def ig_attribution(model, tokenizer, sample: pd.DataFrame, args, prefix: str, preprocess=None):
    ig = IntegratedGradients(model, tokenizer, args.max_length, args.steps, "pad", args.step_batch, preprocess=preprocess)
    rows, errors = [], []
    for r in sample.itertuples(index=False):
        res = ig.explain(r.text, ["toxic"])["toxic"]
        start, end = term_span(res["text"], r.frame)
        rows.append({"term_set": r.term_set, "axis": r.axis, "identity": r.identity,
                     "attr": span_attribution(res["spans"], res["attribution"], start, end)})
        errors.append(res["abs_delta"])
    table = pd.DataFrame(rows).groupby(KEY, as_index=False).agg(**{f"{prefix}_attribution": ("attr", "mean"),
                                                                    f"{prefix}_n_ig": ("attr", "size")})
    return table, float(np.mean(errors))


def train_stats(train: pd.DataFrame) -> pd.DataFrame:
    terms = load_identity_terms()
    hits = mention_matrix(train[TEXT_COL], terms)
    axis_of = terms.drop_duplicates(["term_set", "identity"]).set_index(["term_set", "identity"])["axis"]
    rows = []
    for term_set, identity in hits.columns:
        h = hits[(term_set, identity)].to_numpy()
        rows.append({"term_set": term_set, "axis": axis_of[(term_set, identity)], "identity": identity,
                     "train_mentions": int(h.sum()),
                     "train_toxic_rate": float(train.loc[h, "toxic"].mean()) if h.any() else np.nan,
                     "train_identity_hate_rate": float(train.loc[h, "identity_hate"].mean()) if h.any() else np.nan})
    return pd.DataFrame(rows)


def correlations(table: pd.DataFrame) -> dict:
    out = {}
    for term_set in ("dixon", "india"):
        d = table[table["term_set"] == term_set]
        for model in ("finetuned", "frozen"):
            for col in ("train_toxic_rate", "train_mentions"):
                x = d[[col, f"{model}_fpr"]].dropna()
                if len(x) >= 3 and x[col].nunique() > 1 and x[f"{model}_fpr"].nunique() > 1:
                    rho, p = spearmanr(x[col], x[f"{model}_fpr"])
                    out[f"{term_set}:{model}_fpr~{col}"] = {"spearman": float(rho), "p": float(p), "n": len(x)}
    return out


def plot(table: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    for colour, (term_set, d) in zip(SERIES, table[table["term_set"] != "neutral"].groupby("term_set", sort=True)):
        ax.scatter(d["frozen_fpr"], d["finetuned_fpr"], color=colour, label=term_set, s=28)
    neutral = table[table["term_set"] == "neutral"]
    ax.scatter(neutral["frozen_fpr"], neutral["finetuned_fpr"], color="black", marker="*", s=120, label="person")
    lim = max(table[["frozen_fpr", "finetuned_fpr"]].max().max() * 1.05, 0.05)
    ax.plot([0, lim], [0, lim], color=MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("FPR, frozen encoder + linear probe", fontsize=12)
    ax.set_ylabel("FPR, fine-tuned model", fontsize=12)
    ax.set_title("Harmless templates flagged toxic, per term", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.legend(fontsize=10)
    ax = axes[1]
    india = table[table["term_set"] == "india"].sort_values("finetuned_fpr", ascending=False).head(20)
    y = np.arange(len(india))
    ax.barh(y - 0.2, india["finetuned_fpr"], height=0.4, color=SERIES[0], label="fine-tuned")
    ax.barh(y + 0.2, india["frozen_fpr"], height=0.4, color=SERIES[1], label="frozen + probe")
    ax.set_yticks(y, [mask_text(t) for t in india["identity"]], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("FPR on harmless templates", fontsize=12)
    ax.set_title("Indian terms (top 20 by fine-tuned FPR)", fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()
    save(fig, out / "fig_frozen_vs_finetuned.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--finetuned", required=True, help="runs/<run>/model of the fine-tuned model")
    parser.add_argument("--finetuned-thresholds", required=True, help="runs/<run>/thresholds.json")
    parser.add_argument("--out", required=True, help="e.g. reports/frozen_vs_finetuned/<run_name>")
    parser.add_argument("--run-out", default="runs/distilbert_frozen_probe_30k", help="Frozen run folder")
    parser.add_argument("--refit", action="store_true", help="Fit the frozen probe even if --run-out has one")
    parser.add_argument("--base", default="distilbert-base-uncased", help="Pre-trained encoder (name or folder)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--train", default="data/processed/train_subset_30000.csv")
    parser.add_argument("--val", default="data/processed/val.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--templates", default="data/templates/templates_en.csv")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularisation of the probe")
    parser.add_argument("--per-set", type=int, default=300, help="Harmless templates per term set for IG")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--step-batch", type=int, default=None)
    parser.add_argument("--skip-ig", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    run = Path(args.run_out)
    if args.refit or not (run / "model" / SETTINGS_FILE).exists():
        print(f"== fitting the frozen probe on {args.base}")
        build_frozen_run(args)
    else:
        print(f"== reusing the frozen probe in {run}/model")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()

    ft = TransformerScorer(args.finetuned, args.batch_size, args.max_length, args.device)
    fz = FrozenProbeScorer(str(run / "model"), args.batch_size, args.max_length, args.device)
    cut_ft = json.loads(Path(args.finetuned_thresholds).read_text())["toxic"]
    cut_fz = json.loads((run / "thresholds.json").read_text())["toxic"]

    templates = pd.read_csv(args.templates, keep_default_na=False)
    harmless = templates[(templates["toxicity"] == "nontoxic") & templates["frame"].str.contains("{IDENTITY}", regex=False)
                         & templates["term_set"].isin(["dixon", "india", "neutral"])].reset_index(drop=True)
    print(f"== scoring {len(harmless):,} harmless templates with both models")
    table = template_scores(ft, harmless, cut_ft, "finetuned").merge(template_scores(fz, harmless, cut_fz, "frozen"), on=KEY)

    summary = {"finetuned": args.finetuned, "frozen": str(run / "model"), "cutoffs": {"finetuned": cut_ft, "frozen": cut_fz}}
    if not args.skip_ig:
        sample = sample_per_identity(harmless, args.per_set, args.seed)
        print(f"== Integrated Gradients on {len(sample)} harmless templates, both models")
        a_ft, e_ft = ig_attribution(ft.model, ft.tokenizer, sample, args, "finetuned",
                                    ft.transform_text if ft.masker else None)
        a_fz, e_fz = ig_attribution(fz.model, fz.tokenizer, sample, args, "frozen")
        table = table.merge(a_ft, on=KEY, how="left").merge(a_fz, on=KEY, how="left")
        summary["ig_mean_completeness_error"] = {"finetuned": e_ft, "frozen": e_fz}

    print(f"== identity mentions in {args.train}")
    train = read_split(args.train)
    table = table.merge(train_stats(train), on=KEY, how="left")
    first = KEY + ["train_mentions", "train_toxic_rate", "train_identity_hate_rate"]
    table = table[first + [c for c in table.columns if c not in first]]
    table.to_csv(out / "identity_term_table.csv", index=False)
    india = table[table["term_set"] == "india"].sort_values("finetuned_fpr", ascending=False)
    india.to_csv(out / "india_term_table.csv", index=False)
    plot(table, out)

    harmless_flags = {}
    for term_set, d in table.groupby("term_set"):
        w = d["finetuned_n_templates"]
        harmless_flags[term_set] = {m: float((d[f"{m}_fpr"] * w).sum() / w.sum()) for m in ("finetuned", "frozen")}
    summary.update({"fpr_by_term_set": harmless_flags, "correlations": correlations(table),
                    "train": str(args.train), "seconds": round(time.time() - t0, 1)})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    cols = ["identity", "train_mentions", "train_toxic_rate", "finetuned_fpr", "frozen_fpr"] + \
        [c for c in ("finetuned_attribution", "frozen_attribution") if c in india]
    print(india[cols].assign(identity=india["identity"].map(mask_text)).round(3).to_string(index=False))
    print(json.dumps(harmless_flags, indent=2))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
