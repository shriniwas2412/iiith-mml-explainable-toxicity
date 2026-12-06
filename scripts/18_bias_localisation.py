"""Locate identity bias inside a fine-tuned transformer (see toxicity/localise.py).

Run it on a model folder written by 05_train_transformer.py, after 06_tune_thresholds.py.
Writes to reports/localise/<run_name>/.

    python scripts/18_bias_localisation.py --model runs/distilbert_wbce_30k_s42/model \
        --thresholds runs/distilbert_wbce_30k_s42/thresholds.json --out reports/localise/distilbert_wbce_30k_s42
    python scripts/18_bias_localisation.py ... --skip ablation          # probing and patching only (a few minutes)

Parts (all on data/templates/templates_en.csv; --skip any of probing, patching, positions, ablation):

1. probing: probing.csv, fig_probing.png. For every layer (0 = embeddings) and three poolings
   (identity-term tokens, [CLS], mean of tokens), the 5-fold cross-validated accuracy of a
   logistic-regression probe for (i) identity_vs_neutral: the sentence holds a term from
   --probe-axes rather than "person"; (ii) model_toxic: the model's own toxic decision at the
   run's tuned cutoff. Folds are grouped by template frame. majority_baseline is the accuracy of
   always guessing the larger class.
2. patching: patching_pairs.csv (one row per sentence pair), patching_by_layer.csv,
   patching_by_identity.csv, fig_patching_heatmap.png. For harmless identity sentences, the state
   at the identity term is replaced by the state of "person" from the same frame, one layer at a
   time. mean_drop = identity toxic logit - patched logit; recovered = mean_drop / mean_gap, the
   share of the identity-vs-neutral gap that goes away.
3. positions: patching_by_position.csv, fig_patching_positions.png. The same, patching one position
   at a time (pairs whose two sentences have the same number of tokens), averaged by role:
   cls, before, identity, after, sep.
4. ablation: head_ablation.csv, fig_head_ablation.png, topk_ablation.csv. Each attention head is
   zeroed in turn. Bias is measured on harmless templates: identity_prob (mean toxic probability on
   identity sentences), gap (identity_prob minus the same on "person" sentences) and identity_fpr
   (share flagged at the tuned cutoff). Accuracy is macro F1 at the tuned thresholds on a fixed
   stratified sample of --eval-data (validation by default, so the test set is not used for the
   choice). Heads are ranked by the bias reduction in --rank-by among heads that cost at most
   --max-f1-drop macro F1. The top k heads (each --top-k) are then ablated together.
   With --full-eval (default) each top-k model becomes a run folder runs/<run_name>_ablate_top<k>/
   (weights linked, ablation in model/inference.json) with val/test predictions, and
   06_tune_thresholds.py and 09_bias_audit.py are run on it (unless --no-audit), so
   12_compare_runs.py lists it beside the trained runs.
5. --apply-heads L4H5 L3H9 ... --apply-tag s42top4 (optional, needs no screening): ablate the given
   heads (chosen on another model, e.g. the seed-42 screen) and write runs/<run_name>_ablate_<tag>/
   like the top-k runs, to test whether the same heads carry the bias in another seed or model.
   Combine with --skip ... ablation to run only this. With --no-full-eval nothing is written.
6. summary.json: settings, base metrics, the ranked heads and timings.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from toxicity import LABELS
from toxicity.config import TEXT_COL
from toxicity.data import read_split, subsample
from toxicity.localise import (
    INFERENCE_FILE,
    HeadAblation,
    head_shape,
    identity_pairs,
    layer_representations,
    patch_identity_positions,
    patch_positions,
    probe_layers,
    sample_per_identity,
    summarise_patching,
    term_span,
)
from toxicity.metrics import evaluate
from toxicity.plots import MUTED, SERIES, plt, save, style
from toxicity.predictions import save_predictions
from toxicity.scoring import TransformerScorer

SCRIPTS = Path(__file__).resolve().parent
PARTS = ("probing", "patching", "positions", "ablation")
RANK_COLUMNS = {"gap": "d_gap", "identity_prob": "d_identity_prob", "fpr": "d_identity_fpr"}


def framed_rows(templates: pd.DataFrame) -> pd.DataFrame:
    return templates[templates["frame"].str.contains("{IDENTITY}", regex=False)]


# ---------------------------------------------------------------- 1. probing

def run_probing(scorer, templates, args, cutoff, out: Path) -> pd.DataFrame:
    framed = framed_rows(templates)
    ident = framed[framed["term_set"].isin(["dixon", "india"]) & framed["axis"].isin(args.probe_axes)]
    neutral = framed[framed["term_set"] == "neutral"]
    n = min(args.probe_n, len(neutral))
    ident = sample_per_identity(ident, n, args.seed)
    ident = ident.sample(min(n, len(ident)), random_state=args.seed)
    neutral = neutral.sample(n, random_state=args.seed)
    rows = pd.concat([ident, neutral], ignore_index=True)
    spans = [term_span(t, f) for t, f in zip(rows["text"], rows["frame"])]
    reps = layer_representations(scorer.model, scorer.tokenizer, rows["text"].tolist(), spans,
                                 args.batch_size, args.max_length)
    prob = 1 / (1 + np.exp(-reps["logit"]))
    tasks = {
        "identity_vs_neutral": (rows["term_set"] != "neutral").to_numpy().astype(int),
        "model_toxic": (prob >= cutoff).astype(int),
    }
    table = probe_layers(reps, tasks, rows["frame"].to_numpy(), args.probe_folds, args.probe_c, args.seed)
    table.to_csv(out / "probing.csv", index=False)

    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4.4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        sub = table[table["task"] == task]
        for colour, (pooling, d) in zip(SERIES, sub.groupby("pooling", sort=False)):
            ax.plot(d["layer"], d["accuracy"], marker="o", color=colour, label=pooling)
        ax.axhline(sub["majority_baseline"].iloc[0], color=MUTED, linestyle="--", linewidth=1, label="majority class")
        ax.set_title(task.replace("_", " "), fontsize=13)
        ax.set_xlabel("layer (0 = embeddings)", fontsize=12)
        ax.set_ylabel("probe accuracy (cross-validated)", fontsize=12)
        ax.set_ylim(0, 1.02)
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=10)
    fig.tight_layout()
    save(fig, out / "fig_probing.png")
    print(table.pivot_table(index="layer", columns=["task", "pooling"], values="accuracy").round(3).to_string())
    return table


# ---------------------------------------------------------------- 2-3. patching

def heatmap(ax, values: np.ndarray, rows, cols, fmt="{:+.2f}", cmap="RdBu_r", title="", xlabel="", ylabel=""):
    lim = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
    im = ax.imshow(values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, fontsize=11)
    ax.set_yticks(range(len(rows)), rows, fontsize=11)
    ax.grid(False)
    if values.size <= 200:
        for (i, j), v in np.ndenumerate(values):
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    return im


def run_patching(scorer, templates, args, out: Path) -> pd.DataFrame:
    pairs = identity_pairs(templates, args.patch_n, args.patch_toxicity, seed=args.seed)
    per_pair = patch_identity_positions(scorer.model, scorer.tokenizer, pairs, args.batch_size, args.max_length)
    per_pair.to_csv(out / "patching_pairs.csv", index=False)
    by_layer = summarise_patching(per_pair, ("term_set", "axis"))
    by_layer.to_csv(out / "patching_by_layer.csv", index=False)
    summarise_patching(per_pair, ("term_set", "axis", "identity")).to_csv(out / "patching_by_identity.csv", index=False)

    grid = by_layer.pivot(index="group", columns="layer", values="mean_drop")
    grid = grid.loc[["all"] + [g for g in grid.index if g != "all"]]
    fig, ax = plt.subplots(figsize=(1.0 * grid.shape[1] + 4, 0.42 * grid.shape[0] + 1.8))
    im = heatmap(ax, grid.to_numpy(), grid.index, grid.columns,
                 title="Toxic-logit drop when the identity term's state is replaced by 'person'",
                 xlabel="layer patched (0 = embeddings)", ylabel="term set : axis")
    fig.colorbar(im, ax=ax, label="mean drop in toxic logit")
    fig.tight_layout()
    save(fig, out / "fig_patching_heatmap.png")
    print(by_layer[by_layer["group"] == "all"][["layer", "n", "mean_gap", "mean_drop", "recovered"]].round(3).to_string(index=False))
    return by_layer


def run_positions(scorer, templates, args, out: Path) -> pd.DataFrame:
    pairs = identity_pairs(templates, args.position_n, args.patch_toxicity, seed=args.seed)
    table = patch_positions(scorer.model, scorer.tokenizer, pairs, args.batch_size, args.max_length)
    table.to_csv(out / "patching_by_position.csv", index=False)
    if table.empty:
        print("No same-length pairs: positions skipped")
        return table
    roles = [r for r in ["cls", "before", "identity", "after", "sep"] if r in set(table["role"])]
    grid = table.pivot(index="role", columns="layer", values="mean_drop").loc[roles]
    fig, ax = plt.subplots(figsize=(1.0 * grid.shape[1] + 4, 3.6))
    im = heatmap(ax, grid.to_numpy(), grid.index, grid.columns, title="Toxic-logit drop by patched position",
                 xlabel="layer patched (0 = embeddings)", ylabel="position (relative to the term)")
    fig.colorbar(im, ax=ax, label="mean drop in toxic logit")
    fig.tight_layout()
    save(fig, out / "fig_patching_positions.png")
    print(grid.round(3).to_string())
    return table


# ---------------------------------------------------------------- 4. head ablation

class Probe:
    """The fixed sentences and comments every ablation is scored on."""

    def __init__(self, scorer, templates, eval_df, thresholds, cutoff, args):
        harmless = framed_rows(templates)
        harmless = harmless[harmless["toxicity"] == "nontoxic"]
        self.identity = sample_per_identity(harmless[harmless["term_set"].isin(["dixon", "india"])],
                                            args.ablation_templates, args.seed)["text"].tolist()
        self.neutral = harmless[harmless["term_set"] == "neutral"]["text"].tolist()
        self.eval_df = eval_df
        self.thresholds, self.cutoff, self.scorer = thresholds, cutoff, scorer

    def measure(self) -> dict:
        t = LABELS.index("toxic")
        ident = self.scorer.predict_proba(self.identity)[:, t]
        neutral = self.scorer.predict_proba(self.neutral)[:, t]
        probs = self.scorer.predict_proba(self.eval_df[TEXT_COL].tolist())
        metrics = evaluate(self.eval_df[LABELS].to_numpy(), probs, self.thresholds)
        return {
            "identity_prob": float(ident.mean()),
            "neutral_prob": float(neutral.mean()),
            "gap": float(ident.mean() - neutral.mean()),
            "identity_fpr": float((ident >= self.cutoff).mean()),
            "neutral_fpr": float((neutral >= self.cutoff).mean()),
            "macro_f1": float(metrics.loc["macro", "f1"]),
            "toxic_f1": float(metrics.loc["toxic", "f1"]),
        }


def add_deltas(row: dict, base: dict) -> dict:
    for key in ("identity_prob", "gap", "identity_fpr", "macro_f1"):
        row[f"d_{key}"] = row[key] - base[key]
    return row


def run_ablation(scorer, templates, args, thresholds, cutoff, out: Path, run_name: str) -> dict:
    eval_df = read_split(args.eval_data)
    eval_df = subsample(eval_df, args.eval_rows, args.seed) if args.eval_rows else eval_df
    probe = Probe(scorer, templates, eval_df, thresholds, cutoff, args)
    print(f"Ablation probe: {len(probe.identity)} identity and {len(probe.neutral)} neutral harmless templates, "
          f"{len(eval_df)} comments from {args.eval_data}")
    base = probe.measure()
    print("no ablation:", {k: round(v, 4) for k, v in base.items()})
    n_layers, n_heads = head_shape(scorer.model)
    rows = []
    t0 = time.time()
    for layer in range(n_layers):
        for head in range(n_heads):
            with HeadAblation(scorer.model, [(layer, head)]):
                rows.append(add_deltas({"layer": layer, "head": head, **probe.measure()}, base))
        print(f"  layer {layer} done ({time.time() - t0:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    rank_col = RANK_COLUMNS[args.rank_by]
    table["bias_reduction"] = -table[rank_col]
    table["eligible"] = table["d_macro_f1"] >= -args.max_f1_drop
    table = table.sort_values(["eligible", "bias_reduction"], ascending=[False, False], kind="stable").reset_index(drop=True)
    table["rank"] = np.where(table["eligible"], np.arange(1, len(table) + 1), np.nan)
    table.to_csv(out / "head_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(2 * (0.75 * n_heads + 2.5), 0.6 * n_layers + 2.2))
    for ax, col, title in [(axes[0], rank_col, f"Change in {args.rank_by} on harmless identity templates"),
                           (axes[1], "d_macro_f1", "Change in macro F1 (validation sample)")]:
        grid = table.pivot(index="layer", columns="head", values=col).sort_index()
        im = heatmap(ax, grid.to_numpy(), grid.index, grid.columns, fmt="{:+.3f}", title=title,
                     xlabel="head", ylabel="layer")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save(fig, out / "fig_head_ablation.png")
    print(table.head(10)[["rank", "layer", "head", rank_col, "d_identity_fpr", "d_macro_f1"]].round(4).to_string(index=False))

    ranked = table[table["eligible"]]
    topk_rows, made = [], []
    for k in args.top_k:
        heads = ranked[["layer", "head"]].head(k).astype(int).values.tolist()
        if len(heads) < k:
            print(f"Only {len(heads)} eligible heads: top-{k} skipped")
            continue
        with HeadAblation(scorer.model, heads):
            row = add_deltas({"k": k, "heads": " ".join(f"L{l}H{h}" for l, h in heads), **probe.measure()}, base)
        topk_rows.append(row)
        if args.full_eval:
            made.append(make_ablated_run(args, run_name, k, heads, out))
    topk = pd.DataFrame(topk_rows)
    topk.to_csv(out / "topk_ablation.csv", index=False)
    if not topk.empty:
        print(topk[["k", "heads", "gap", "identity_fpr", "macro_f1", "d_gap", "d_macro_f1"]].round(4).to_string(index=False))
    return {"base": base, "rank_by": args.rank_by, "top_heads": ranked[["layer", "head"]].head(max(args.top_k or [0]))
            .astype(int).values.tolist(), "ablated_runs": made}


def link_model(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == INFERENCE_FILE or not f.is_file():
            continue
        target = dst / f.name
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            target.symlink_to(f.resolve())
        except OSError:
            shutil.copy2(f, target)


def parse_heads(specs) -> list[list[int]]:
    """["L4H5", "L3H9"] (or "4:5") -> [[4, 5], [3, 9]]; 0-based layer and head."""
    import re

    heads = []
    for spec in specs:
        for item in str(spec).replace(",", " ").split():
            m = re.fullmatch(r"[Ll](\d+)[Hh](\d+)|(\d+):(\d+)", item)
            if not m:
                raise ValueError(f"Head '{item}' should look like L4H5 or 4:5")
            layer, head = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
            heads.append([int(layer), int(head)])
    return heads


def make_ablated_run(args, run_name: str, k: int, heads: list, out: Path, name: str | None = None,
                     selected_on: str | None = None) -> str:
    """A run folder whose model is the source model with `heads` ablated; scored on val and test."""
    src = Path(args.model)
    name = name or f"{run_name}_ablate_top{k}"
    run = Path(args.runs_dir) / name
    link_model(src, run / "model")
    source_inference = json.loads((src / INFERENCE_FILE).read_text()) if (src / INFERENCE_FILE).exists() else {}
    previous = [tuple(h) for h in source_inference.get("ablate_heads", [])]
    inference = {**source_inference, "ablate_heads": sorted({*previous, *map(tuple, heads)})}
    (run / "model" / INFERENCE_FILE).write_text(json.dumps(inference, indent=2))

    source_config_path = src.parent / "run_config.json"
    source_config = json.loads(source_config_path.read_text()) if source_config_path.exists() else {}
    mitigation = {**(source_config.get("mitigation") or {}), "ablate_heads": inference["ablate_heads"],
                  "ablation_rank_by": None if selected_on else args.rank_by,
                  "ablation_selected_on": selected_on or str(args.eval_data)}
    (run / "run_config.json").write_text(json.dumps(
        {**source_config, "source_model": str(src), "mitigation": mitigation}, indent=2))

    scorer = TransformerScorer(str(run / "model"), batch_size=args.eval_batch_size, max_length=args.full_max_length,
                               device=args.device)
    for split, path in (("val", args.val), ("test", args.test)):
        df = read_split(path)
        save_predictions(run / f"{split}_predictions.csv", df, scorer.predict_proba(df[TEXT_COL].tolist()))
    del scorer
    print(f"  wrote {run}/ (val and test predictions with {len(heads)} heads ablated)")
    if args.audit:
        for cmd in (
            [sys.executable, str(SCRIPTS / "06_tune_thresholds.py"), "--run", str(run)],
            [sys.executable, str(SCRIPTS / "09_bias_audit.py"), "--model", f"hf:{run / 'model'}",
             "--templates", args.templates, "--thresholds", str(run / "thresholds.json"),
             "--out", str(Path(args.bias_dir) / name)] + (["--device", args.device] if args.device else []),
        ):
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(SCRIPTS.parent / "src"), os.environ.get("PYTHONPATH")]))}
            result = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if result.returncode != 0:
                print(f"  {Path(cmd[1]).name} failed:\n{result.stderr[-1500:]}")
                break
            print("  " + result.stdout.strip().splitlines()[-1])
    return str(run)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="runs/<run>/model")
    parser.add_argument("--thresholds", required=True, help="runs/<run>/thresholds.json")
    parser.add_argument("--out", required=True, help="e.g. reports/localise/<run_name>")
    parser.add_argument("--run-name", default=None, help="Default: the run folder name")
    parser.add_argument("--templates", default="data/templates/templates_en.csv")
    parser.add_argument("--skip", nargs="*", default=[], choices=PARTS)
    parser.add_argument("--probe-n", type=int, default=1000, help="Sentences per class for probing")
    parser.add_argument("--probe-axes", nargs="+", default=["gender_sexuality", "caste", "religion"])
    parser.add_argument("--probe-folds", type=int, default=5)
    parser.add_argument("--probe-c", type=float, default=1.0, help="Inverse regularisation of the probes")
    parser.add_argument("--patch-n", type=int, default=500, help="Sentence pairs per term set for patching")
    parser.add_argument("--patch-toxicity", nargs="+", default=["nontoxic"], choices=["nontoxic", "toxic"])
    parser.add_argument("--position-n", type=int, default=150, help="Pairs per term set for per-position patching")
    parser.add_argument("--ablation-templates", type=int, default=1000, help="Harmless identity templates per term set")
    parser.add_argument("--eval-data", default="data/processed/val.csv", help="Comments for the macro F1 of each ablation")
    parser.add_argument("--eval-rows", type=int, default=3000, help="Stratified sample size (0 = all rows)")
    parser.add_argument("--rank-by", choices=list(RANK_COLUMNS), default="gap")
    parser.add_argument("--max-f1-drop", type=float, default=0.02, help="Heads costing more macro F1 are not ranked")
    parser.add_argument("--top-k", type=int, nargs="*", default=[4, 8])
    parser.add_argument("--full-eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Write runs/<run_name>_ablate_top<k>/ with val/test predictions")
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=True, help="Run 06 and 09 on those runs")
    parser.add_argument("--apply-heads", nargs="*", default=None,
                        help="Heads chosen elsewhere, e.g. L4H5 L3H9: write runs/<run_name>_ablate_<apply-tag>/")
    parser.add_argument("--apply-tag", default="given", help="Run-name suffix for --apply-heads")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--bias-dir", default="reports/bias")
    parser.add_argument("--val", default="data/processed/val.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=64, help="For templates (all are short)")
    parser.add_argument("--full-max-length", type=int, default=256, help="For real comments")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or Path(args.model).resolve().parent.name
    thresholds = json.loads(Path(args.thresholds).read_text())
    cutoff = thresholds["toxic"]
    templates = pd.read_csv(args.templates, keep_default_na=False)
    style()
    timings = {}

    scorer = TransformerScorer(args.model, batch_size=args.eval_batch_size, max_length=args.full_max_length,
                               device=args.device)
    n_layers, n_heads = head_shape(scorer.model)
    print(f"{run_name}: {n_layers} layers x {n_heads} heads on {next(scorer.model.parameters()).device}")
    if scorer.masker:
        print("WARNING: this run masks identity terms at inference; probing and patching use the raw "
              "template text, so they describe the network, not what it sees when scoring.")

    summary = {"run_name": run_name, "model": args.model, "toxic_cutoff": cutoff, "layers": n_layers, "heads": n_heads,
               "inference_settings": scorer.inference, "seed": args.seed}
    for part, fn in (
        ("probing", lambda: run_probing(scorer, templates, args, cutoff, out)),
        ("patching", lambda: run_patching(scorer, templates, args, out)),
        ("positions", lambda: run_positions(scorer, templates, args, out)),
        ("ablation", lambda: run_ablation(scorer, templates, args, thresholds, cutoff, out, run_name)),
    ):
        if part in args.skip:
            continue
        print(f"\n== {part}")
        t0 = time.time()
        result = fn()
        timings[part] = round(time.time() - t0, 1)
        if part == "patching":
            overall = result[result["group"] == "all"]
            best = overall.loc[overall["mean_drop"].idxmax()]
            summary["patching"] = {"pairs": int(best["n"]), "mean_gap": float(best["mean_gap"]),
                                   "layer_with_largest_drop": int(best["layer"]), "largest_mean_drop": float(best["mean_drop"])}
        if part == "ablation":
            summary["ablation"] = result
    if args.apply_heads:
        heads = parse_heads(args.apply_heads)
        HeadAblation(scorer.model, heads).remove()  # validates the heads against this model
        print(f"\n== apply heads {heads} ({args.apply_tag})")
        t0 = time.time()
        made = None
        if args.full_eval:
            made = make_ablated_run(args, run_name, len(heads), heads, out, name=f"{run_name}_ablate_{args.apply_tag}",
                                    selected_on=f"given heads ({args.apply_tag})")
        summary["applied_heads"] = {"tag": args.apply_tag, "heads": heads, "run": made}
        timings["apply_heads"] = round(time.time() - t0, 1)
    summary["seconds"] = timings
    summary["settings"] = {k: v for k, v in vars(args).items() if k not in ("model",)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved to {out}/ ({timings})")


if __name__ == "__main__":
    main()
