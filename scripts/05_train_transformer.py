"""Fine-tune DistilBERT on the six toxicity labels and save its predictions.

Needs a GPU for the full data: run it in the Kaggle / Colab notebook.

    python scripts/05_train_transformer.py --loss weighted_bce --out runs/distilbert_wbce
    python scripts/05_train_transformer.py --loss focal --out runs/distilbert_focal
    python scripts/05_train_transformer.py --train data/processed/train_subset_30000.csv --out runs/distilbert_30k
    python scripts/05_train_transformer.py --identity-weight 3 --out runs/distilbert_wbce_idw3

    python scripts/05_train_transformer.py --cda --train data/processed/train_subset_30000.csv --out runs/distilbert_wbce_30k_cda_s42
    python scripts/05_train_transformer.py --identity-mask --train data/processed/train_subset_30000.csv --out runs/distilbert_wbce_30k_mask_s42

--identity-weight c multiplies the loss of non-toxic training comments that
mention a Dixon or Indian identity term by c (Vaidya et al., 2020).

--cda adds counterfactual copies of every training comment that mentions an identity
term, with each term swapped for another term of the same axis and the labels kept
(--cda-copies per comment, seeded by --seed). Validation and test are not changed.
--cda-nontoxic-only (implies --cda) copies only comments with no positive label, so
identity terms gain harmless contexts but toxic comments are not copied onto other groups.

    python scripts/05_train_transformer.py --cda-nontoxic-only --train data/processed/train_subset_30000.csv --out runs/distilbert_wbce_30k_cdant_s42

--identity-mask replaces every identity term with --mask-token in training, validation
and test text. The setting is saved in <out>/model/inference.json, so every later
scorer of the model folder (06, 09, 17, 18, 19) applies the same mask on its own.

Both use toxicity/counterfactual.py and skip the ambiguous terms listed there (old, black,
straight, ...) unless --keep-ambiguous is given. The settings and row counts are written
to run_config.json under "mitigation".

Then run scripts/06_tune_thresholds.py on the output folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from toxicity import LABELS, load_config
from toxicity.config import TEXT_COL
from toxicity.data import read_split
from toxicity.counterfactual import AMBIGUOUS_TERMS, TERM_SETS, IdentityMasker, counterfactual_augment
from toxicity.lexicon import load_identity_terms, mentions_any
from toxicity.localise import INFERENCE_FILE
from toxicity.metrics import evaluate
from toxicity.predictions import save_predictions
from toxicity.scoring import TransformerScorer
from toxicity.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--train", default=None)
    parser.add_argument("--val", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--model", default=None, help="Hugging Face model name or local folder")
    parser.add_argument("--loss", choices=["bce", "weighted_bce", "focal"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--identity-weight", type=float, default=1.0, help="Weight for non-toxic identity mentions")
    parser.add_argument("--cda", action="store_true", help="Counterfactual augmentation of identity mentions")
    parser.add_argument("--cda-copies", type=int, default=2, help="Counterfactual copies per comment with a mention")
    parser.add_argument("--cda-nontoxic-only", action="store_true",
                        help="CDA on non-toxic comments only (all six labels 0); implies --cda")
    parser.add_argument("--identity-mask", action="store_true", help="Replace identity terms by --mask-token (train and inference)")
    parser.add_argument("--mask-token", default="person")
    parser.add_argument("--term-sets", nargs="+", default=list(TERM_SETS), help="Lexicon term sets used by --cda / --identity-mask")
    parser.add_argument("--keep-ambiguous", action="store_true", help="Also swap/mask ambiguous terms such as 'old' and 'black'")
    args = parser.parse_args()
    if args.cda_nontoxic_only:
        args.cda = True

    cfg = load_config(args.config)
    overrides = {"loss": args.loss, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr}
    cfg["train"].update({key: value for key, value in overrides.items() if value is not None})
    if args.model:
        cfg["model"]["name"] = args.model
    if args.seed is not None:
        cfg["seed"] = args.seed

    processed = Path(cfg["data"]["processed_dir"])
    train = read_split(args.train or processed / "train.csv")
    val = read_split(args.val or processed / "val.csv")
    test = read_split(args.test or processed / "test.csv")
    out = Path(args.out or f"runs/transformer_{cfg['train']['loss']}_seed{cfg['seed']}")

    mitigation = {"identity_weight": args.identity_weight, "cda": None, "identity_mask": None}
    inference = {}
    exclude = () if args.keep_ambiguous else AMBIGUOUS_TERMS
    if args.cda or args.identity_mask:
        terms = load_identity_terms()
        print("Identity terms per term set:", terms.drop_duplicates(["term_set", "identity"])["term_set"].value_counts().to_dict())
        if "india" in args.term_sets and "india" not in set(terms["term_set"]):
            print("WARNING: no Indian terms found (run scripts/07_fetch_bias_resources.py first)")
    if args.cda:
        train, stats = counterfactual_augment(train, terms, args.cda_copies, cfg["seed"], args.term_sets, exclude,
                                              nontoxic_only=args.cda_nontoxic_only)
        mitigation["cda"] = stats
        print(f"CDA: {stats['rows_with_identity']:,} of {stats['rows_in']:,} training comments mention an identity term; "
              f"added {stats['rows_added']:,} counterfactual rows ({stats['rows_out']:,} rows in all)")
        print("  comments with a mention, by axis:", stats["rows_with_identity_by_axis"])
        if args.cda_nontoxic_only:
            print(f"  non-toxic only: {stats['rows_with_identity_toxic_skipped']:,} toxic comments with a mention not copied")
    # Weights are found on the unmasked text (after CDA, so copies are weighted too).
    weights = None
    if args.identity_weight != 1.0:
        terms = load_identity_terms()
        nontoxic_identity = mentions_any(train[TEXT_COL], terms) & (train[LABELS].sum(axis=1) == 0).to_numpy()
        weights = np.where(nontoxic_identity, args.identity_weight, 1.0)
        print(f"Identity weight {args.identity_weight} on {int(nontoxic_identity.sum()):,} training rows")
    if args.identity_mask:
        masker = IdentityMasker.from_terms(terms, args.mask_token, args.term_sets, exclude)
        counts = {name: masker.count(df[TEXT_COL]) for name, df in (("train", train), ("val", val), ("test", test))}
        train = train.assign(**{TEXT_COL: masker.transform(train[TEXT_COL])})
        val = val.assign(**{TEXT_COL: masker.transform(val[TEXT_COL])})
        # The test set is masked by the scorer, which reads inference.json.
        inference["identity_mask"] = masker.to_dict()
        mitigation["identity_mask"] = {"token": args.mask_token, "term_sets": list(args.term_sets),
                                       "excluded_terms": sorted(exclude), "n_patterns": len(masker.patterns),
                                       "rows_masked": counts}
        print(f"Identity mask '{args.mask_token}' ({len(masker.patterns)} patterns): rows with a mention {counts}")

    result = train_model(train, val, cfg, out, device=args.device, sample_weight=weights,
                         extra_config={"mitigation": mitigation})
    if inference:
        (out / "model" / INFERENCE_FILE).write_text(json.dumps(inference, indent=2))
    print(f"Best epoch {result['best_epoch']} (validation mean PR-AUC {result['best_val_pr_auc']:.4f})")

    scorer = TransformerScorer(
        str(out / "model"),
        batch_size=cfg["train"]["eval_batch_size"],
        max_length=cfg["model"]["max_length"],
        device=args.device,
    )
    test_prob = scorer.predict_proba(test[TEXT_COL].tolist())
    save_predictions(out / "test_predictions.csv", test, test_prob)
    print("\ntest metrics at a flat 0.5 cutoff:")
    print(evaluate(test[LABELS].to_numpy(), test_prob).round(4))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
