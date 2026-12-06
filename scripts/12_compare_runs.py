"""Collect every run that has tuned test metrics into one comparison table.

Reads runs/*/test_metrics_tuned.csv (and flat), plus reports/bias/<run>/summary.json
when it exists. The seed and the bias mitigation (from runs/<run>/run_config.json:
CDA, identity mask, identity weight, or ablated heads) are listed when recorded, and
base_model (the pre-trained model) is added to the CSV.
macro_roc_auc is the mean ROC-AUC over the six labels on the scored test rows (the
Kaggle competition metric), recomputed from runs/<run>/test_predictions.csv so runs made
before it was reported get it too.
Writes reports/compare/runs_table.csv and runs_table.md.

    python scripts/12_compare_runs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from toxicity import LABELS
from toxicity.predictions import load_predictions


def describe_mitigation(run_config: dict) -> str:
    """Short text for the mitigation recorded in a run_config.json ("none" if nothing)."""
    m = run_config.get("mitigation") or {}
    parts = []
    if m.get("cda"):
        parts.append(f"cda x{m['cda']['copies']}" + (" non-toxic only" if m["cda"].get("nontoxic_only") else ""))
    if m.get("identity_mask"):
        parts.append(f"identity mask '{m['identity_mask']['token']}'")
    if m.get("identity_weight", 1.0) not in (None, 1.0):
        parts.append(f"identity weight {m['identity_weight']:g}")
    if m.get("ablate_heads"):
        parts.append("ablate " + " ".join(f"L{l}H{h}" for l, h in m["ablate_heads"]))
    return ", ".join(parts) or "none"


def base_model(run_config: dict) -> str | None:
    """Pre-trained model behind a run: the frozen probe's encoder, else config.model.name."""
    frozen = run_config.get("frozen_probe") or {}
    if frozen.get("base"):
        return f"{frozen['base']} (frozen)"
    return ((run_config.get("config") or {}).get("model") or {}).get("name")


def macro_roc_auc(predictions_path: Path) -> float | None:
    """Mean of the per-label ROC-AUCs (labels with both classes only)."""
    from sklearn.metrics import roc_auc_score

    if not predictions_path.exists():
        return None
    _, y_true, y_prob = load_predictions(predictions_path)
    scores = [roc_auc_score(y_true[:, j], y_prob[:, j]) for j in range(len(LABELS)) if 0 < y_true[:, j].sum() < len(y_true)]
    return float(sum(scores) / len(scores)) if scores else None


def main() -> None:
    rows = []
    for tuned_path in sorted(Path("runs").glob("*/test_metrics_tuned.csv")):
        run = tuned_path.parent
        tuned = pd.read_csv(tuned_path, index_col=0)
        flat = pd.read_csv(run / "test_metrics_flat.csv", index_col=0) if (run / "test_metrics_flat.csv").exists() else None
        row = {
            "run": run.name,
            "macro_f1_flat": flat.loc["macro", "f1"] if flat is not None else None,
            "macro_f1_tuned": tuned.loc["macro", "f1"],
            "micro_f1_tuned": tuned.loc["micro", "f1"],
            "macro_pr_auc": tuned.loc["macro", "pr_auc"],
            "macro_roc_auc": macro_roc_auc(run / "test_predictions.csv"),
            **{f"f1_{label}": tuned.loc[label, "f1"] for label in LABELS},
        }
        summary = Path("reports/bias") / run.name / "summary.json"
        if summary.exists():
            sets = json.loads(summary.read_text())["term_sets"]
            for term_set in ("dixon", "india"):
                if term_set in sets:
                    row[f"{term_set}_fpr"] = sets[term_set]["fpr"]
                    row[f"{term_set}_gmean_bpsn_auc"] = sets[term_set].get("gmean_bpsn_auc")
        config_path = run / "run_config.json"
        if config_path.exists():
            run_config = json.loads(config_path.read_text())
            row["seed"] = (run_config.get("config") or {}).get("seed")
            row["mitigation"] = describe_mitigation(run_config)
            row["base_model"] = base_model(run_config)
        rows.append(row)
    table = pd.DataFrame(rows)
    out = Path("reports/compare")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "runs_table.csv", index=False)
    columns = [c for c in ["run", "mitigation", "seed", "macro_f1_flat", "macro_f1_tuned", "macro_pr_auc", "macro_roc_auc", "f1_threat",
                           "dixon_fpr", "india_fpr", "dixon_gmean_bpsn_auc"] if c in table]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in table[columns].itertuples(index=False):
        lines.append("| " + " | ".join("" if v is None or (isinstance(v, float) and v != v) else
                                        str(int(v)) if c == "seed" else
                                        f"{v:.4f}" if isinstance(v, float) else str(v)
                                        for c, v in zip(columns, r)) + " |")
    (out / "runs_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
