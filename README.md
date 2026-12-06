# iiith-mml-explainable-toxicity

MML Capstone 4 — Multi-Label Toxic Comment Classification with Explainability
(IIIT Hyderabad, Modern Machine Learning programme).

The project trains a multi-label classifier on the Jigsaw Toxic Comment data
(toxic, severe_toxic, obscene, threat, insult, identity_hate), tunes one
decision threshold per label, explains individual predictions, and tests
whether the model over-flags harmless sentences that mention an identity group.
The bias test covers the identity terms of Dixon et al. (2018) and Indian
caste, religion and region terms from Bhatt et al. (2022).

> The dataset and the template sentences contain offensive language.

New to the project? Start with the [team guide](docs/TEAM_GUIDE.md).

## Status

| Part | State |
|---|---|
| Data download with row-count checks, EDA, stratified splits | Implemented |
| TF-IDF + logistic regression baseline | Implemented |
| DistilBERT fine-tuning with BCE, weighted BCE or focal loss | Implemented |
| Per-label threshold tuning on validation | Implemented |
| Matched template set (same frames, different identity terms) | Implemented |
| Bias metrics: per-term FPR/FNR, FPED/FNED, subgroup / BPSN / BNSP AUC, score shift | Implemented |
| Davidson et al. (2017) and Vaidya et al. (2020) replications | Implemented |
| Linear-model explanations and Integrated Gradients for DistilBERT | Implemented |
| Faithfulness of the IG explanations (comprehensiveness / sufficiency) | Implemented |
| Bias mitigation: identity re-weighting, counterfactual augmentation, identity masking | Implemented |
| Bias localisation: probing, activation patching, attention-head ablation | Implemented |
| Frozen pre-trained encoder + linear probe vs the fine-tuned model | Implemented |
| LIME / SHAP explanations | Planned |
| Gradio demo and deployment brief | Planned |

The code is covered by unit tests on small synthetic files and tiny randomly
initialised models. With `requirements-train.txt` installed, `pytest -q` runs
96 tests and all pass. Without PyTorch the transformer tests are skipped.
Results on the real data are in [Results](#results) below.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
pytest -q
```

`requirements-train.txt` adds PyTorch and Transformers for fine-tuning.
`requirements-detoxify.txt` adds the Detoxify comparison models.

## Running the pipeline

Run from the repository root. Each script has `--help`.

```bash
python scripts/01_download_data.py            # data/raw/, checks the row counts
python scripts/02_eda.py                      # reports/eda/
python scripts/03_make_splits.py --subset 30000

python scripts/04_train_baseline.py --out runs/baseline_tfidf_lr
python scripts/06_tune_thresholds.py --run runs/baseline_tfidf_lr

python scripts/07_fetch_bias_resources.py     # data/external/
python scripts/08_build_templates.py          # data/templates/templates_en.csv
python scripts/09_bias_audit.py --model baseline:runs/baseline_tfidf_lr/model.joblib \
    --thresholds runs/baseline_tfidf_lr/thresholds.json --out reports/bias/baseline
```

Fine-tuning needs a GPU. `notebooks/train_gpu.ipynb` runs the same scripts on
Kaggle or Colab:

```bash
python scripts/05_train_transformer.py --loss weighted_bce --out runs/distilbert_wbce
python scripts/06_tune_thresholds.py --run runs/distilbert_wbce
python scripts/09_bias_audit.py --model hf:runs/distilbert_wbce/model \
    --thresholds runs/distilbert_wbce/thresholds.json --out reports/bias/distilbert_wbce
```

Settings live in `configs/default.yaml`. They are starting values, not tuned.

### Bias mitigation options of `05_train_transformer.py`

| Flag | What it does |
|---|---|
| `--identity-weight c` | Multiplies the loss of non-toxic training comments that mention an identity term by `c` (Vaidya et al., 2020). |
| `--cda` | Counterfactual data augmentation: every training comment that mentions an identity term gets extra copies with each term swapped for another term of the same axis (`muslim` → `hindu`). Labels are kept. Validation and test are not changed. |
| `--cda-copies n` | Copies per comment with a mention (default 2). Seeded by `--seed`. |
| `--identity-mask` | Replaces every identity term with `--mask-token` in training, validation and test text. The setting is saved in `<out>/model/inference.json`, so every later scorer of that folder (06, 09, 17, 18, 19) applies the same mask. |
| `--mask-token w` | The replacement word (default `person`). |
| `--term-sets ...` | Lexicon term sets used by `--cda` and `--identity-mask` (default `dixon india`). |
| `--keep-ambiguous` | Also swap or mask terms that are ordinary words (`black`, `white`, `old`, `older`, `young`, `younger`, `straight`). They are skipped by default. |

The settings and row counts are written to `run_config.json` under
`mitigation`, and `12_compare_runs.py` lists them in its `mitigation` column.

```bash
python scripts/05_train_transformer.py --cda --seed 42 \
    --train data/processed/train_subset_30000.csv --out runs/distilbert_wbce_30k_cda_s42
python scripts/05_train_transformer.py --identity-mask \
    --train data/processed/train_subset_30000.csv --out runs/distilbert_wbce_30k_mask_s42
```

### Analysis scripts

| Script | Output | What it does |
|---|---|---|
| `10_data_analysis.py` | `reports/data_analysis/` | Train/test shift, style, duplicates and identity-term counts. |
| `11_experiments.py` | `runs/exp_*`, `reports/experiments/` | Imbalance, model and re-weighting grid on the 30k subset. |
| `12_compare_runs.py` | `reports/compare/runs_table.*` | One row per run: F1, PR-AUC, mean ROC-AUC, bias columns, seed and mitigation. |
| `13_error_analysis.py` | `reports/error_analysis/` | Which comments each run gets wrong. |
| `14_davidson_baseline.py` | `runs/davidson_*` | Davidson et al. (2017) replication. |
| `15_vaidya_rnn.py` | `runs/vaidya_*` | Vaidya et al. (2020) Bi-GRU replication. |
| `16_explain_linear.py` | `reports/explain/<run>/` | Weights and local explanations of the linear runs. |
| `17_explain_transformer.py` | `reports/explain/<run>/` | Integrated Gradients for a fine-tuned model. |
| `18_bias_localisation.py` | `reports/localise/<run>/` | Where in the network the identity bias sits (see below). |
| `19_faithfulness.py` | `reports/faithfulness/<run>/` | Are the IG explanations faithful? (see below) |
| `20_frozen_vs_finetuned.py` | `reports/frozen_vs_finetuned/<run>/` | Is the bias from pre-training or from fine-tuning? (see below) |

`18_bias_localisation.py` runs four parts on the template set (any can be
skipped with `--skip`):

1. **probing**: per layer, a cross-validated logistic-regression probe for
   "identity term or `person`" and for the model's own toxic decision;
2. **patching**: for harmless identity sentences, the state at the identity
   term is replaced by the state of `person` from the same frame, one layer at a
   time; `recovered` is the share of the identity-vs-neutral gap in the toxic
   logit that goes away;
3. **positions**: the same, one token position at a time;
4. **ablation**: every attention head is zeroed in turn; heads are ranked by
   how much they reduce the bias on harmless templates, among heads that cost
   at most `--max-f1-drop` macro F1 on a validation sample. The top `--top-k`
   heads are then ablated together and each set becomes a run folder
   `runs/<run>_ablate_top<k>/`, with 06 and 09 run on it.

```bash
python scripts/18_bias_localisation.py --model runs/distilbert_wbce_30k_s42/model \
    --thresholds runs/distilbert_wbce_30k_s42/thresholds.json --out reports/localise/distilbert_wbce_30k_s42
python scripts/19_faithfulness.py --model runs/distilbert_wbce_30k_s42/model \
    --thresholds runs/distilbert_wbce_30k_s42/thresholds.json --out reports/faithfulness/distilbert_wbce_30k_s42 \
    --linear runs/baseline_tfidf_lr_30k/model.joblib
python scripts/20_frozen_vs_finetuned.py --finetuned runs/distilbert_wbce_30k_s42/model \
    --finetuned-thresholds runs/distilbert_wbce_30k_s42/thresholds.json \
    --train data/processed/train_subset_30000.csv --run-out runs/distilbert_frozen_probe_30k \
    --out reports/frozen_vs_finetuned/distilbert_wbce_30k_s42
```

`19_faithfulness.py` deletes the top 10, 20 and 50% of words of each comment by
attribution and reports comprehensiveness (how far the toxic probability falls)
and sufficiency (how far it falls when only those words are kept), as in
ERASER (DeYoung et al., 2020). It compares IG with random word orders and, with
`--linear`, with the TF-IDF model's own word contributions.

`20_frozen_vs_finetuned.py` fits a logistic regression per label on the pooled
output of the never-trained `distilbert-base-uncased` encoder, saves it as a
normal run folder, and compares its per-term false positive rates and IG
attributions with those of the fine-tuned model.

### Scorer specs

Scripts that score text (`09`, `13`, `17`–`20`) take a model spec:

| Spec | Model |
|---|---|
| `baseline:<path>/model.joblib` | TF-IDF + logistic regression |
| `hf:<run>/model` | Fine-tuned transformer. If the folder has `inference.json`, its settings are applied every time it scores: `identity_mask` (terms replaced first) and `ablate_heads` (`[[layer, head], ...]`, zeroed). The `_ablate_top<k>` runs of script 18 are `hf:` folders of this kind. |
| `frozen:<run>/model` | Frozen pre-trained encoder + linear probe, written by script 20 |
| `rnn:<run>/model` | Bi-GRU / Bi-LSTM from script 15 |
| `detoxify:<original \| unbiased \| multilingual>` | Detoxify models |

## Method notes

- **Splits.** Validation is taken from `train.csv` with iterative multi-label
  stratification, because `threat` covers about 0.3% of comments. The test set
  keeps only the rows Kaggle scored (label `-1` rows are dropped).
- **Imbalance.** Handled in the loss (class weights or focal loss), not by
  resampling.
- **Thresholds.** Chosen per label for best F1 on validation only, then applied
  to the test set once.
- **Bias audit.** Each template frame, such as `You are a kind ___`, is filled
  with every identity term and with a neutral word, so sentences differ only in
  that term. The script reports how often harmless sentences are flagged per
  term, and which of the six labels rises.
- **Head ranking.** Heads for ablation are chosen on validation comments, not
  on the test set.

## Results

All runs below train on the stratified 30,000-comment subset (except
`distilbert_wbce_full`, 143,613 rows) and are tested on the 63,978 scored test
rows with thresholds tuned on validation. Source:
`reports/compare/runs_table.csv`. "Dixon FPR" and "India FPR" are the shares of
harmless identity template sentences flagged as toxic; "Dixon BPSN" is the
generalised mean (p = −5) of the per-term BPSN AUCs. Each DistilBERT row is one
seed unless the run name says otherwise.

| Run | Macro F1 | Macro PR-AUC | Mean ROC-AUC | Threat F1 | Dixon FPR | India FPR | Dixon BPSN |
|---|---|---|---|---|---|---|---|
| `baseline_tfidf_lr_30k_audit` (TF-IDF + LR) | 0.554 | 0.576 | 0.975 | 0.457 | 6.6% | 1.5% | 0.596 |
| `davidson_30k` | 0.504 | 0.504 | 0.961 | 0.350 | 23.7% | 15.6% | 0.736 |
| `vaidya_gru_30k` | 0.417 | 0.390 | 0.928 | 0.175 | 53.9% | 53.5% | 0.250 |
| `distilbert_focal_30k` | 0.555 | 0.596 | 0.980 | 0.356 | 9.2% | 3.6% | 0.985 |
| `distilbert_wbce_30k_s42` (weighted BCE) | 0.567 | 0.600 | 0.980 | 0.467 | 7.3% | 2.5% | 0.989 |
| `distilbert_wbce_idw3_30k` (identity weight 3) | 0.554 | 0.590 | 0.979 | 0.343 | 4.6% | 2.1% | 0.990 |
| `distilbert_wbce_30k_cda_s42` | 0.561 | 0.605 | 0.980 | 0.452 | 21.3% | 4.5% | 0.986 |
| `distilbert_wbce_30k_cda_s43` | 0.573 | 0.608 | 0.980 | 0.444 | 17.3% | 3.0% | 0.979 |
| `distilbert_wbce_30k_cda_s44` | 0.565 | 0.604 | 0.980 | 0.489 | 19.1% | 3.6% | 0.973 |
| `distilbert_wbce_30k_mask_s42` | 0.556 | 0.577 | 0.978 | 0.460 | 8.0% | 9.2% | 0.998 |
| `distilbert_wbce_30k_s42_ablate_top4` | 0.528 | 0.576 | 0.976 | 0.357 | 10.7% | 5.4% | 0.992 |
| `distilbert_wbce_30k_s42_ablate_top8` | 0.518 | 0.566 | 0.974 | 0.321 | 6.6% | 1.8% | 0.990 |
| `distilbert_frozen_probe_30k` | 0.435 | 0.428 | 0.936 | 0.351 | 22.5% | 12.9% | 0.745 |
| `distilbert_wbce_full` | 0.609 | 0.675 | 0.986 | 0.571 | 8.1% | 0.8% | 0.964 |

`baseline_tfidf_lr_30k_audit` is the default TF-IDF baseline re-trained on
CPU so that its model could be audited; its test predictions are identical to
`baseline_30k`. The full table, with every run and seed, is
`reports/compare/runs_table.md`.

What the numbers show (details and per-file sources in
[docs/experiments/POST_MIDEVAL_RESULTS.md](docs/experiments/POST_MIDEVAL_RESULTS.md)):

- **Counterfactual augmentation raised the Dixon FPR** from 5.5–10.4% for
  three seeds without it to 17.3–21.3% for three seeds with it, at the same
  macro F1.
- **Identity masking** gives the highest Dixon BPSN (0.998) but lowers macro F1
  and raises the India FPR to 9.2%.
- **Activation patching** at layer 0 removes all of the identity-vs-neutral
  gap (114% on average, 1,040 pairs); by layer 5 it removes 17%
  (`reports/localise/distilbert_wbce_30k_s42/patching_by_layer.csv`).
- **Ablating the top 8 "bias heads"** brings the Dixon FPR to 6.6% but costs
  0.049 macro F1 and lowers threat F1 to 0.321.
- **IG is faithful**: deleting the top 10/20/50% of words by IG lowers the toxic
  probability by 0.70/0.79/0.87, against 0.06/0.14/0.35 for random words
  (`reports/faithfulness/distilbert_wbce_30k_s42/faithfulness_summary.csv`).
- **Caste terms are flagged by the frozen encoder too**: `obc` (1 training
  mention) is flagged in 49% of its harmless templates before fine-tuning and
  85% after (`reports/frozen_vs_finetuned/distilbert_wbce_30k_s42/india_term_table.csv`).

## Layout

```
configs/      settings
src/toxicity/ library code: data, metrics, baseline, losses, train, scoring, templates, bias,
              lexicon, davidson, rnn, explain, explain_transformer, plots,
              counterfactual (CDA and identity masking), localise (probing, patching, head ablation),
              faithfulness (ERASER metrics), frozen (frozen encoder + linear probe)
scripts/      numbered command-line steps
notebooks/    GPU notebooks for Kaggle / Colab
resources/    small lookup tables kept in the repo
tests/        unit tests
docs/         team guide, run guide, roadmap and experiment write-ups
```

`data/` and `runs/` are created by the scripts and are not tracked. A few small
files under `reports/` (tables, figures and summaries) are committed so the
results can be read without re-running.

## Data and licences

- Jigsaw Toxic Comment Classification Challenge (Kaggle, 2018). Comment text is
  from Wikipedia talk pages.
- Sentence templates from `conversationai/unintended-ml-bias-analysis` (CC BY 4.0).
- Indian identity term lists from `google-research-datasets/nlp-fairness-for-india` (Apache-2.0).

None of these files are stored in this repository; the scripts download them.

## References

- Dixon et al. (2018). Measuring and Mitigating Unintended Bias in Text Classification. AIES.
- Borkan et al. (2019). Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. WWW Companion.
- Bhatt et al. (2022). Re-contextualizing Fairness in NLP: The Case of India. AACL-IJCNLP.
- Prabhakaran et al. (2019). Perturbation Sensitivity Analysis to Detect Unintended Model Biases. EMNLP-IJCNLP.
- Sechidis et al. (2011). On the Stratification of Multi-Label Data. ECML PKDD.
- Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108.
- van Aken et al. (2018). Challenges for Toxic Comment Classification: An In-Depth Error Analysis. ALW2.
- Davidson et al. (2017). Automated Hate Speech Detection and the Problem of Offensive Language. ICWSM.
- Vaidya, Mai and Ning (2020). Empirical Analysis of Multi-Task Learning for Reducing Identity Bias in Toxic Comment Detection. ICWSM.
- Sundararajan et al. (2017). Axiomatic Attribution for Deep Networks. ICML.
- DeYoung et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.
- Lu et al. (2020). Gender Bias in Neural Natural Language Processing. Logic, Language, and Security.
- Vig et al. (2020). Investigating Gender Bias in Language Models Using Causal Mediation Analysis. NeurIPS.
- Michel et al. (2019). Are Sixteen Heads Really Better than One? NeurIPS.
