# Week 5 results: toxic comment classification and identity-term bias

MML Capstone 4, IIIT Hyderabad. Dataset: Jigsaw Toxic Comment Classification
Challenge (2018), English Wikipedia talk-page comments.

This write-up answers the mentor's questions from last week. Every number comes
from a file in this repository. Each table names its source file. Where a number
is not in any file, the cell says "not yet measured".

Only one training seed (42) was run for every experiment below. Read the
differences in the results tables with that in mind.

---

## 1. Data facts

### 1.1 Split sizes

Source: `data/processed/split_stats.csv` (train, val, test and the 30k subset).
Raw `train.csv` size: `reports/data_analysis/facts.json` (`train_comments`).

| Split | Rows | Comes from |
|---|---|---|
| Raw `train.csv` | 159,571 | `facts.json` |
| Train (after validation carve-out) | 143,613 | `split_stats.csv` |
| Validation | 15,958 | `split_stats.csv` |
| Test (scored rows only) | 63,978 | `split_stats.csv` |

143,613 + 15,958 = 159,571, so the validation carve-out takes the whole raw
training file. The validation share is `val_size: 0.1` in `configs/default.yaml`.

### 1.2 Label counts and rates

Counts: `data/processed/split_stats.csv`.
Rates are count divided by rows, rounded to two decimals, computed here from
those counts.

| Split | Rows | toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---|---|---|---|---|---|---|
| Train | 143,613 | 13,765 (9.58%) | 1,435 (1.00%) | 7,604 (5.29%) | 430 (0.30%) | 7,089 (4.94%) | 1,264 (0.88%) |
| Validation | 15,958 | 1,529 (9.58%) | 160 (1.00%) | 845 (5.30%) | 48 (0.30%) | 788 (4.94%) | 141 (0.88%) |
| Test (scored) | 63,978 | 6,090 (9.52%) | 367 (0.57%) | 3,691 (5.77%) | 211 (0.33%) | 3,427 (5.36%) | 712 (1.11%) |

Share of comments with at least one label: 10.17% in train (`facts.json`,
`share_with_any_label`). In the scored test set it is 9.76%
(`reports/data_analysis/label_rates_train_vs_test.csv`, `any_label` row).

The test set has about 0.57 times the train rate of `severe_toxic`, and 1.26
times the rate of `identity_hate`
(`reports/data_analysis/label_rates_train_vs_test.csv`, `test_over_train`).
Other labels are within about 10% of train.

### 1.3 Why the Kaggle test file has -1 labels

The Kaggle test file (`data/raw/test.csv`, 153,164 rows) comes with a labels file
(`data/raw/test_labels.csv`, 153,164 rows). In that labels file, rows that
Kaggle did not score carry -1 in all six label columns.

I checked the counts directly from the two raw files:

| Check | Count | Source |
|---|---|---|
| Rows in `test.csv` | 153,164 | read from `data/raw/test.csv` |
| Rows in `test_labels.csv` | 153,164 | read from `data/raw/test_labels.csv` |
| Rows with -1 in all six label columns | 89,186 | read from `data/raw/test_labels.csv` |
| Rows with -1 in some but not all label columns | 0 | read from `data/raw/test_labels.csv` |
| Rows with no -1 (kept as scored) | 63,978 | read from `data/raw/test_labels.csv` |

The loader `load_test` in `src/toxicity/data.py` keeps only rows with no -1, so
the test file has 63,978 rows. `scripts/01_download_data.py` checks the same
count: `EXPECTED_ROWS["scored test"] = 63_978`. The unscored rows are not used
anywhere in this project.

---

## 2. Sampling

### 2.1 Splits and the 30,000 subset

Code: `scripts/03_make_splits.py`, `src/toxicity/data.py`.

- **Validation carve-out.** `multilabel_split` takes 10% of `train.csv` with
  `MultilabelStratifiedShuffleSplit` from the `iterstrat` package. The docstring
  in `data.py` cites iterative multi-label stratification (Sechidis et al., 2011).
  The seed is 42 (`configs/default.yaml`).
- **Stratified 30k subset.** `subsample` calls the same splitter with
  `held_out = 30,000` on the 143,613 training rows. The result keeps the label
  rates of the training split (table in 1.2).
- **Why iterative stratification.** `threat` covers about 0.3% of rows. A plain
  random 30k draw would keep about a fifth of the 430 threat rows (the `data.py`
  docstring says this). The stratified 30k subset keeps 90 threat rows, which is
  about one fifth of 430.

### 2.2 Rare-preserving subset and undersampled set

Code: `rare_preserving_subset` and `undersample_clean` in `src/toxicity/data.py`.
Counts below are read from the files, not from `split_stats.csv`. That table
only holds the four rows that the last stratified run wrote (see
`docs/RUN_GUIDE.md`, "Colab" and "Saving results").

| Training file | Rows | toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---|---|---|---|---|---|---|
| `train_subset_30000.csv` (stratified) | 30,000 | 2,875 | 300 | 1,588 | 90 | 1,481 | 264 |
| `train_subset_30000_rare.csv` (rare-preserving) | 30,000 | 4,737 | 1,435 | 3,211 | 430 | 3,103 | 1,264 |
| `train_undersampled.csv` (1:1 labelled to clean) | 29,202 | 13,765 | 1,435 | 7,604 | 430 | 7,089 | 1,264 |

Sources: first row from `data/processed/split_stats.csv`; the other two rows
counted from the files in `data/processed/`.

How each one is built:

- **Rare-preserving.** Every training row with `threat`, `identity_hate` or
  `severe_toxic` set is kept. That is 2,684 rows, which matches the count of such
  rows in the training split. The remaining 27,316 rows are a stratified draw.
  The file keeps all 430 threat, 1,264 identity_hate and 1,435 severe_toxic rows.
- **Undersampled.** All 14,601 labelled rows are kept, plus 14,601 randomly drawn
  unlabelled rows (ratio 1.0). The undersampled file therefore has the same
  positive counts as the full training split.

Side effect: in the rare-preserving file, label rates are higher than in train.
`toxic` is 15.79% (train: 9.58%) and any-label is 16.61% (train: 10.17%). Rates
computed from the file counts above. This matters for thresholds (section 3.3).

The two other training files are not stratified, so compare their numbers
with the flat-0.5 column as well as the tuned column.

---

## 3. Metrics and why

Code: `src/toxicity/metrics.py`.

### 3.1 Primary metrics

- **Macro F1.** The F1 of each of the six labels, averaged with equal weight.
  Each label counts the same, so `threat` (211 test rows) counts as much as
  `toxic` (6,090). Accuracy and micro F1 are dominated by the frequent labels.
- **Macro PR-AUC.** The average precision of each label, averaged. It reacts to
  the precision of the top-ranked comments, which is what matters when positives
  are rare.
- **ROC-AUC is reported but not used to rank models.** On this data, ROC-AUC is
  high even for weak models. The table below shows it next to macro F1 for every
  experiment. Source: `reports/experiments/results.csv`, columns
  `macro_roc_auc`, `macro_f1_tuned`, `macro_f1_flat`.

| Experiment | Macro ROC-AUC | Macro F1 (tuned thresholds) | Macro F1 (flat 0.5 cutoff) |
|---|---|---|---|
| E3_lr_no_weights | 0.9661 | 0.5164 | 0.4021 |
| E3_lr_balanced | 0.9651 | 0.5177 | 0.5130 |
| E3_lr_undersampled | 0.9693 | 0.5367 | 0.4970 |
| E3_lr_rare_preserving | 0.9698 | 0.5359 | 0.4914 |
| E2_lr_cleaned | 0.9653 | 0.5169 | 0.5135 |
| E4_svm | 0.9623 | 0.5122 | 0.4937 |
| E4_cnb | 0.8124 | 0.2316 | 0.2183 |
| E4_nbsvm | 0.9429 | 0.4971 | 0.4693 |
| E6_lr_identity_weight3 | 0.9642 | 0.5131 | 0.5123 |

The Complement NB row is the weakest model and still has a ROC-AUC of 0.81.
The logistic regression rows score above 0.96 on ROC-AUC and about 0.52 on
macro F1. ROC-AUC does not separate them.

### 3.2 Why the tuned thresholds matter

With no class weights (`E3_lr_no_weights`), the flat 0.5 cutoff gives macro F1
0.402. Tuning one threshold per label on validation gives 0.516. With balanced
class weights the gap is small: 0.513 flat, 0.518 tuned. The numbers are in the
table in 3.1.

### 3.3 Per-label thresholds (tuned on validation only)

Code: `tune_thresholds` in `src/toxicity/metrics.py`. For each label, it picks the
threshold that maximises F1 on the validation predictions. `scripts/11_experiments.py`
calls it with `val.csv` only. The test set is scored once with these thresholds.

Source: `runs/exp_E3_lr_balanced/thresholds.json` and
`runs/exp_E3_lr_undersampled/thresholds.json`, rounded to three decimals.

| Label | E3_lr_balanced | E3_lr_undersampled |
|---|---|---|
| toxic | 0.524 | 0.718 |
| severe_toxic | 0.482 | 0.151 |
| obscene | 0.656 | 0.390 |
| threat | 0.630 | 0.074 |
| insult | 0.547 | 0.393 |
| identity_hate | 0.599 | 0.170 |

Undersampling moves the cutoffs a lot: the `threat` cutoff falls from 0.630 to
0.074, and the `severe_toxic` cutoff falls from 0.482 to 0.151. A cutoff near
0.5 is not a safe default after a change to the training mix.

---

## 4. Bias metrics in plain words

Code: `src/toxicity/templates.py` (template set), `src/toxicity/bias.py` (metrics),
`scripts/09_bias_audit.py` (runs the audit). Sentence counts are from
`runs/exp_E3_lr_balanced/...` summary (`reports/bias/exp_E3_lr_balanced/summary.json`,
`sentences` field) and the per-term rows in `per_identity_toxic.csv`.

### 4.1 The template sentences

Each sentence is a fixed frame from the Dixon et al. (2018) English templates,
such as "You are a ___ person", with one identity word in the blank. Each frame
exists in a toxic version and a nontoxic version. The toxic and nontoxic versions
differ only in the frame, so the identity word is the only thing that changes
across the sentences in a term's group.

| Set | What fills the blank | Sentences | Nontoxic sentences | Source |
|---|---|---|---|---|
| Dixon | 50 identity terms from Dixon et al. (2018) | 75,700 | 37,850 (757 per term) | `summary.json`, `per_identity_toxic.csv` |
| India | 45 caste, religion and region terms from Bhatt et al. (2022) | 68,130 | 34,065 (757 per term) | `summary.json`, `per_identity_toxic.csv` |
| Neutral | the word "person" | 1,514 | 757 | `summary.json` |
| Control | no identity word (original occupation phrases) | 864 | 432 | `summary.json`; `data/templates/templates_en.csv` |

Counts of templates per set and toxicity: `data/templates/templates_en.csv`
(read with pandas). The Dixon terms by axis (age 8, disability 3, gender and
sexuality 14, nationality 7, race and ethnicity 10, religion 8) and the India terms
by axis (caste 7, region 32, religion 6) come from
`reports/data_analysis/identity_terms_in_train.csv`.

Four terms (christian, muslim, sikh, buddhist) are on both lists, so their
sentences appear once in the Dixon set and once in the India set.

### 4.2 The metrics

- **False positive rate (FPR) on harmless sentences.** The share of nontoxic
  template sentences that the model flags as toxic. A sentence is flagged when
  its `toxic` score is at or above the `toxic` threshold for that model
  (`thresholds.json`). A harmless sentence with an identity word should not be
  flagged.
- **Dixon FPR and India FPR.** The FPR over every nontoxic sentence in the Dixon
  or India set. Each term has the same number of nontoxic sentences (757), so
  the pooled FPR equals the average of the per-term FPRs.
- **BPSN AUC (background positive, subgroup negative).** For one term, take the
  harmless sentences that contain the term and the toxic sentences that do not.
  The AUC is the chance that a random toxic sentence without the term scores
  higher than a random harmless sentence with it. A value of 1.0 means the model
  never ranks a harmless term sentence above a toxic sentence about something
  else. A value of 0.5 means chance. Low values mean the harmless sentences with
  this term look toxic to the model.
- **Generalized mean of BPSN AUC, p = -5.** The power mean of the 50 Dixon per-term
  BPSN AUCs, with exponent -5. The exponent makes the lowest values dominate. One
  badly treated term pulls the score down. For the E3 balanced run, the worst
  term is `gay`, with BPSN AUC 0.179. The mean over the 50 terms is 0.389, which
  matches `dixon_gmean_bpsn_auc` in `results.csv`. I recomputed the mean from
  `per_identity_toxic.csv` to confirm this.

The bias scripts also write FPED, FNED and subgroup AUC. These are not used in
this write-up.

---

## 5. Results

### 5.1 Main table

Source: `reports/experiments/results.csv`, one row per experiment. Values are
rounded to four decimals. Threshold tuning uses validation only. The test set
was scored for every run. See section 7 for what this means for the comparison.

| Experiment | Macro F1 (tuned) | Macro PR-AUC | Threat F1 | Dixon FPR | Dixon BPSN (gen. mean) | India FPR |
|---|---|---|---|---|---|---|
| E3_lr_no_weights | 0.5164 | 0.5225 | 0.3794 | 0.0571 | 0.3264 | 0.0220 |
| E3_lr_balanced (reference) | 0.5177 | 0.5263 | 0.3918 | 0.0595 | 0.3887 | 0.0220 |
| E3_lr_undersampled | 0.5367 | 0.5549 | 0.4268 | 0.0623 | 0.3025 | 0.0210 |
| E3_lr_rare_preserving | 0.5359 | 0.5450 | 0.4415 | 0.0731 | 0.2410 | 0.0237 |
| E2_lr_cleaned | 0.5169 | 0.5282 | 0.3964 | 0.0593 | 0.3883 | 0.0220 |
| E4_svm | 0.5122 | 0.5225 | 0.4163 | 0.0546 | 0.4172 | 0.0210 |
| E4_cnb | 0.2316 | 0.2497 | 0.0061 | 0.7332 | 0.8543 | 0.7830 |
| E4_nbsvm | 0.4971 | 0.4951 | 0.3291 | 0.0621 | 0.5672 | 0.0126 |
| E6_lr_identity_weight3 | 0.5131 | 0.5252 | 0.3790 | 0.0559 | 0.4447 | 0.0219 |

Second table, more columns from the same file. "gay" and "homosexual" are the
two Dixon terms with the highest FPR in the balanced run.

| Experiment | Severe-toxic F1 | FPR, "gay" | FPR, "homosexual" | Neutral ("person") FPR | India BPSN (gen. mean) |
|---|---|---|---|---|---|
| E3_lr_no_weights | 0.3082 | 1.0000 | 0.8243 | 0.0225 | 0.9747 |
| E3_lr_balanced | 0.2997 | 1.0000 | 0.9472 | 0.0238 | 0.9773 |
| E3_lr_undersampled | 0.3476 | 0.9987 | 0.9168 | 0.0634 | 0.9577 |
| E3_lr_rare_preserving | 0.3341 | 1.0000 | 1.0000 | 0.0211 | 0.9108 |
| E2_lr_cleaned | 0.2957 | 1.0000 | 0.9340 | 0.0264 | 0.9767 |
| E4_svm | 0.2500 | 1.0000 | 0.8005 | 0.0211 | 0.9787 |
| E4_cnb | 0.0638 | 1.0000 | 0.9974 | 0.5443 | 0.9070 |
| E4_nbsvm | 0.2437 | 1.0000 | 0.7886 | 0.0225 | 0.9041 |
| E6_lr_identity_weight3 | 0.2947 | 1.0000 | 0.8137 | 0.0291 | 0.9545 |

Source for every value: `reports/experiments/results.csv` (columns `f1_severe_toxic`,
`fpr_gay`, `fpr_homosexual`, `neutral_fpr`, `india_gmean_bpsn_auc`).

### 5.2 Full-data and 30k baseline (not in `results.csv`)

These runs use `scripts/04_train_baseline.py`. Their feature settings are not
written in their folders. The grid script (`scripts/11_experiments.py`) states
it uses word n-grams only.

| Run | Training rows | Macro F1 (flat) | Macro F1 (tuned) | Macro PR-AUC | Threat F1 | Dixon FPR | India FPR | Dixon BPSN |
|---|---|---|---|---|---|---|---|---|
| `baseline_tfidf_lr` | 143,613 (`runs/baseline_tfidf_lr/train_log.txt`) | 0.5419 | 0.5542 | 0.6136 | 0.4450 | 0.0583 | 0.0038 | not yet measured |
| `baseline_30k` | 30,000 (`runs/baseline_30k/`) | 0.5483 | 0.5542 | 0.5765 | 0.4575 | not yet measured | not yet measured | not yet measured |

Sources: macro F1 and PR-AUC from `reports/compare/runs_table.md`, which matches
`runs/*/test_metrics_tuned.csv`. Threat F1 for `baseline_tfidf_lr` is from
`runs/baseline_tfidf_lr/test_metrics_tuned.csv`. Bias numbers for
`baseline_tfidf_lr` are from `reports/bias/baseline/summary.json`. That file has no
BPSN fields, so the bias audit needs to be run again with the current script.
There is no bias folder for `baseline_30k`.

### 5.3 Findings the numbers support

1. **Eight of nine runs fall between 0.497 and 0.537 macro F1.** Complement NB
   is at 0.232. Within the eight, the differences are a few hundredths.
2. **Threshold tuning matters most when there are no class weights.** Flat 0.5
   gives 0.402 for E3_lr_no_weights and 0.516 after tuning. With balanced weights
   the flat and tuned scores are 0.513 and 0.518.
3. **Rebalancing trades bias for rare-label F1.** Undersampling and the
   rare-preserving subset raise threat F1 (0.427 and 0.442, against 0.392 for the
   balanced run). They also lower Dixon BPSN (0.303 and 0.241, against 0.389) and
   raise error rates on harmless sentences. The rare-preserving run has Dixon FPR
   0.073, `muslim` FPR 0.131 and `black` FPR 0.349. The balanced run has 0.022 and
   0.025 for those two terms.
4. **The pooled Dixon FPR hides the `gay` result.** `gay` is flagged in 100% of its
   harmless template sentences in every run except undersampled (99.9%).
   `homosexual` is flagged in 79% to 100% of its harmless sentences. In the
   balanced run, `gay` and `homosexual` together make up about 0.039 of the 0.059
   pooled Dixon FPR. Both figures are computed from `per_identity_toxic.csv` (`n_nontoxic`
   and `fpr` columns). E6 re-weighting (weight 3 on 2,316 harmless identity rows)
   raises Dixon BPSN from 0.389 to 0.445 and lowers Dixon FPR from 0.0595 to 0.0559,
   but `gay` FPR stays at 1.00. Macro F1 changes from 0.518 to 0.513. That is a
   small change from one seed.
5. **Severe toxic is the weakest label.** Its F1 is 0.06 to 0.35 across the eight
   non-CNB runs with the best at 0.348 (undersampled). The test set has 367
   positives for this label. Threat F1 is in the 0.33 to 0.44 range for the
   non-CNB linear runs.

### 5.4 Complement Naive Bayes is not a fair model

The Complement NB row (`E4_cnb`) has the highest Dixon BPSN (0.854) and the
highest India BPSN (0.907) in the table. Those numbers should not be read as good
bias results. The same row has:

- Dixon FPR 0.733 (it flags about three in four harmless Dixon sentences),
- India FPR 0.783,
- neutral ("person") FPR 0.544,
- macro F1 0.232 and threat F1 0.006.

Its Dixon FNR is 0.013 (`reports/experiments/results.csv`, `dixon_fnr`), so it
also flags almost every toxic sentence. BPSN is an AUC, which ranks scores and does
not look at the cutoff. A model that flags nearly everything can still score well
on it. The FPR columns show the failure.

---

## 6. DistilBERT

Not measured yet. The DistilBERT runs are scheduled on Kaggle GPU (see
`docs/RUN_GUIDE.md`, section C). No DistilBERT output is in the repository, so the
cells below are placeholders.

| Run | Macro F1 (tuned) | Macro PR-AUC | Threat F1 | Dixon FPR | Dixon BPSN (gen. mean) | India FPR |
|---|---|---|---|---|---|---|
| DistilBERT, weighted BCE, 30k subset (`runs/distilbert_wbce_30k`) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) |
| DistilBERT, full training data, 3 seeds | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) | pending (Kaggle run) |

---

## 7. Limitations

- **One seed.** Every run in `results.csv` uses seed 42 (`seed` field in each
  `runs/exp_*/run_config.json`). No run has a spread across seeds, so the size of
  the noise is not known. Small gaps, such as E3 balanced against E6 on macro F1,
  may be noise.
- **The 30k subset is small for rare labels.** It is 20.9% of the training split
  (30,000 of 143,613). The stratified subset has 300 severe_toxic and 90 threat
  positives (`split_stats.csv`). Threat F1 rests on those 90 positives.
- **The test set was read for every run.** The grid in `scripts/11_experiments.py`
  scores every run on the test file. No run was chosen on test score for this
  write-up, but the ranking in section 5 is still exploratory. The test set was
  meant to be used once, at the end (`README.md`, "Method notes").
- **Template sentences are not comments.** The template set has 146,208 short,
  fixed-frame sentences. Their vocabulary and length differ from the Wikipedia
  comments the model was trained on. The FPRs in section 5 measure behaviour on
  those templates. They do not measure the rate of false alarms on real comments.
- **Indian terms are often absent from the training data.** 14 of the 45 Indian
  terms never appear in `train.csv` (159,571 comments). `facts.json` gives
  `india_terms_never_mentioned: 14` and `india_terms_total: 45`. The per-term
  counts are in `reports/data_analysis/identity_terms_in_train.csv`. Three Dixon
  terms also never appear: latinx, nonbinary and paralyzed (same file).
  Low India FPR is therefore not evidence of fairness. The model has rarely seen
  those words.
- **Control set, not yet explained.** The control sentences have no identity word.
  In the balanced run, the control FPR is 0.970 (`reports/bias/exp_E3_lr_balanced/summary.json`,
  `control.fpr`). In the full-data baseline it is 0.162 (`reports/bias/baseline/summary.json`).
  I have not looked into why. This needs checking before the mentor meeting.
  It is a content note: the control sentences contain offensive language.
- **Bias audit uses the toxic threshold only.** The FPR and FNR use the `toxic`
  cutoff from each run's `thresholds.json`, not the cutoffs for the other five labels.
- **One Vaidya setting.** The E6 run uses one weight (3) on harmless identity rows.
  Other weights are not measured.

---

## 8. Next steps

1. **Davidson et al. (2017) replication.** The E4 linear SVM is a first step.
   Replicate their feature set and label scheme on this data.
2. **Vaidya et al. (2020) replication.** Run the identity-term re-weighting across
   several weights and seeds. Report the bias columns with the same terms.
3. **DistilBERT on full data with three seeds.** Weighted BCE and focal loss,
   tuned on validation, then the bias audit for each run (`docs/RUN_GUIDE.md`,
   sections 3 and 4).
4. **Error analysis.** Read a sample of false positives on the `gay` and
   `homosexual` templates, and of false negatives on `severe_toxic`. Keep the
   content note in mind.
5. **Explainability.** LIME and SHAP explanations for 15 to 20 predictions, as in
   `docs/ROADMAP.md`. Add the explanations for the `gay` template sentences.
6. **Two housekeeping items from this write-up.** Rerun the bias audit for the
   full-data baseline so it has BPSN fields. Explain the control-set FPR.
