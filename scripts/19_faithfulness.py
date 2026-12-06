"""Faithfulness of Integrated Gradients explanations: ERASER comprehensiveness and sufficiency.

See toxicity/faithfulness.py for the definitions. Run it on a model folder written by
05_train_transformer.py, after 06_tune_thresholds.py. Writes to reports/faithfulness/<run_name>/.

    python scripts/19_faithfulness.py --model runs/distilbert_wbce_30k_s42/model \
        --thresholds runs/distilbert_wbce_30k_s42/thresholds.json --out reports/faithfulness/distilbert_wbce_30k_s42 \
        --linear runs/baseline_tfidf_lr_30k/model.joblib

Comments: --n real test comments (default 300) of 3 to --max-words words, sampled with --seed
from those the transformer flags as toxic at its tuned cutoff (runs/<run>/test_predictions.csv
joined to --test). Without the predictions file, comments labelled toxic are used.

Methods, all for the `toxic` label, each deleting the top 10/20/50% of words (--pcts):
  ig                      Integrated Gradients word attributions, scored by the transformer
  random                  a random word order (--seed), scored by the transformer
  linear_on_transformer   the linear model's exact word contributions, scored by the transformer
                          (with --linear): does the cheap explanation find what the transformer uses?
  linear                  the linear model's contributions, scored by the linear model itself
  linear_random           a random order, scored by the linear model
IG and random use the tokenizer's words (punctuation is a word); the linear methods use
letter/digit runs, the linear explainer's units.

Outputs: faithfulness_per_comment.csv (one row per comment, method and k: probabilities before and
after deletion), faithfulness_summary.csv (means with standard errors per method and k, plus AOPC
= the mean over k), fig_faithfulness.png and summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from toxicity import LABELS
from toxicity.explain_transformer import IntegratedGradients
from toxicity.faithfulness import erasure_scores, summarise, word_spans
from toxicity.plots import MUTED, SERIES, plt, save, style
from toxicity.scoring import TransformerScorer

LABEL = "toxic"
COLOURS = {"ig": SERIES[0], "random": MUTED, "linear_on_transformer": SERIES[2],
           "linear": SERIES[1], "linear_random": "#b9b8b3"}


def pick_comments(preds_path: Path, test_path: Path, cutoff: float, n: int, max_words: int, seed: int) -> tuple[pd.DataFrame, str]:
    test = pd.read_csv(test_path, keep_default_na=False)
    words = test["comment_text"].str.split().str.len()
    test = test[words.between(3, max_words)]
    if preds_path.exists():
        preds = pd.read_csv(preds_path, usecols=["id", f"prob_{LABEL}"])
        df = test.merge(preds, on="id")
        df = df[df[f"prob_{LABEL}"] >= cutoff]
        how = f"predicted {LABEL} at cutoff {cutoff:.4f}"
    else:
        df = test[test[LABEL] == 1]
        how = f"labelled {LABEL} (no predictions file)"
    return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True), how


def plot(summary: pd.DataFrame, run_name: str, out: Path) -> None:
    by_pct = summary[summary["pct"] != "aopc"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric, note in [(axes[0], "comprehensiveness", "higher = more faithful"),
                             (axes[1], "sufficiency", "lower = more faithful")]:
        for method, d in by_pct.groupby("method", sort=False):
            x = d["pct"].astype(float)
            ax.errorbar(x, d[metric], yerr=d[f"{metric}_se"], marker="o", capsize=3,
                        color=COLOURS.get(method, SERIES[0]), label=method)
        ax.set_xlabel("% of words in the rationale (top-ranked)", fontsize=12)
        ax.set_ylabel(f"{metric} (drop in p({LABEL}))", fontsize=12)
        ax.set_title(f"{metric.capitalize()} ({note})", fontsize=13)
        ax.tick_params(labelsize=11)
        ax.axhline(0, color=MUTED, linewidth=0.8)
    axes[0].legend(fontsize=10)
    fig.suptitle(f"ERASER faithfulness: {run_name}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, out / "fig_faithfulness.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="runs/<run>/model")
    parser.add_argument("--thresholds", required=True, help="runs/<run>/thresholds.json")
    parser.add_argument("--out", required=True, help="e.g. reports/faithfulness/<run_name>")
    parser.add_argument("--predictions", help="Default: test_predictions.csv next to thresholds.json")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--linear", default=None, help="model.joblib of a TF-IDF + logistic regression run (optional)")
    parser.add_argument("--n", type=int, default=300, help="Number of comments")
    parser.add_argument("--max-words", type=int, default=100)
    parser.add_argument("--pcts", type=float, nargs="+", default=[10, 20, 50])
    parser.add_argument("--steps", type=int, default=50, help="Integrated Gradients steps")
    parser.add_argument("--step-batch", type=int, default=None)
    parser.add_argument("--baseline", choices=["pad", "mask"], default="pad")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_name = out.name
    thresholds = json.loads(Path(args.thresholds).read_text())
    preds = Path(args.predictions) if args.predictions else Path(args.thresholds).parent / "test_predictions.csv"
    comments, how = pick_comments(preds, Path(args.test), thresholds[LABEL], args.n, args.max_words, args.seed)
    print(f"{len(comments)} test comments, {how}")
    if comments.empty:
        raise SystemExit("No comments to explain")
    style()
    t0 = time.time()
    j = LABELS.index(LABEL)

    scorer = TransformerScorer(args.model, batch_size=args.batch_size, max_length=args.max_length, device=args.device)
    ig = IntegratedGradients(scorer.model, scorer.tokenizer, args.max_length, args.steps, args.baseline,
                             args.step_batch, preprocess=scorer.transform_text if scorer.masker else None)

    def transformer_prob(texts):
        return scorer.predict_proba(texts)[:, j]

    texts, spans, attrs, deltas = [], [], [], []
    for i, text in enumerate(comments["comment_text"], 1):
        res = ig.explain(text, [LABEL])[LABEL]
        texts.append(res["text"])
        spans.append(res["spans"])
        attrs.append(res["attribution"])
        deltas.append(res["abs_delta"])
        if i % 50 == 0:
            print(f"  IG {i}/{len(comments)} ({time.time() - t0:.0f}s)", flush=True)
    rng = np.random.default_rng(args.seed)
    tables = [
        erasure_scores(texts, spans, attrs, transformer_prob, args.pcts, "ig"),
        erasure_scores(texts, spans, [rng.random(len(s)) for s in spans], transformer_prob, args.pcts, "random"),
    ]

    if args.linear:
        import joblib

        from toxicity.explain import LinearExplainer

        # joblib files can run code when loaded: only load files you created.
        pipeline = joblib.load(args.linear)
        explainer = LinearExplainer(pipeline)

        def linear_prob(batch):
            return np.asarray(pipeline.predict_proba(list(batch)))[:, j]

        raw = comments["comment_text"].tolist()
        lin_spans = [word_spans(t) for t in raw]
        lin_scores = [explainer.explain_text(t, LABEL)["contribution"] for t in raw]
        tables += [
            erasure_scores(raw, lin_spans, lin_scores, transformer_prob, args.pcts, "linear_on_transformer"),
            erasure_scores(raw, lin_spans, lin_scores, linear_prob, args.pcts, "linear"),
            erasure_scores(raw, lin_spans, [rng.random(len(s)) for s in lin_spans], linear_prob, args.pcts, "linear_random"),
        ]

    per_comment = pd.concat(tables, ignore_index=True)
    per_comment.insert(1, "id", comments["id"].to_numpy()[per_comment["text_index"]])
    per_comment.to_csv(out / "faithfulness_per_comment.csv", index=False)
    summary = summarise(per_comment)
    summary.to_csv(out / "faithfulness_summary.csv", index=False)
    plot(summary, run_name, out)
    print(summary.round(4).to_string(index=False))

    info = {
        "run_name": run_name,
        "label": LABEL,
        "n_comments": len(comments),
        "selection": how,
        "pcts": args.pcts,
        "methods": per_comment["method"].unique().tolist(),
        "ig_steps": args.steps,
        "ig_baseline": args.baseline,
        "ig_mean_completeness_error": float(np.mean(deltas)),
        "aopc": summary[summary["pct"] == "aopc"].set_index("method")[["comprehensiveness", "sufficiency"]].to_dict("index"),
        "linear_model": args.linear,
        "device": str(ig.device),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
