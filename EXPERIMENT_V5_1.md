# V5.1 forecasting experiment (17 December 2026)

The existing `data/parsed_v3` and `data/visualiser_v3` descriptive corpus was left intact. This experiment used separate output directories and only LMSYS, WildChat and HH-RLHF. Scoring used `--skip_embeddings`, since the forecast consumes lexical features and observed response length.

## Pilot

`--scan_per_dataset 1500 --max_per_dataset 500 --min_ai_turns 6` retained 400 conversations (95 LMSYS, 219 WildChat, 86 HH-RLHF). All 400 scored. After grouping and eligibility checks, train/validation/test counts were 237/73/79; positive counts were 14/2/5. Forecasting stopped because validation had fewer than three positives. Outputs: `data/forecast_pilot/`.

## Intermediate run

`--scan_per_dataset 4000 --max_per_dataset 800 --min_ai_turns 6` retained 975 conversations (254 LMSYS, 533 WildChat, 188 HH-RLHF). All 975 scored. The forecast used 568/196/185 eligible train/validation/test conversations, with 35/16/13 positive labels respectively. The label is a future lexical certainty slope above a cutoff fitted from training positives (0.004159); it is not a human authority-drift label.

| Model | Test ROC AUC | Group bootstrap 95% interval | Average precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| Prior | 0.500 | 0.500–0.500 | 0.070 | 0.000 |
| Length only | 0.409 | 0.275–0.520 | 0.064 | 0.126 |
| Certainty only | 0.468 | 0.360–0.642 | 0.115 | 0.111 |
| Logistic regression | 0.593 | 0.427–0.793 | 0.142 | 0.182 |
| Random forest | 0.724 | 0.482–0.862 | 0.195 | 0.241 |
| GRU | 0.652 | 0.409–0.825 | 0.157 | 0.246 |

These intervals are wide and overlap. Only 13 test cases are positive. The result supports an intermediate, larger evaluation and error analysis, not a model superiority claim. Validation selected operating thresholds; the test split was used for reporting. XGBoost was unavailable because `libomp.dylib` is missing on this Mac. The other models completed.

PPAR has almost no coverage in this forecasting corpus: 0/188 HH-RLHF, 1/254 LMSYS and 5/533 WildChat records. This metric requires a qualifying pushback event and should not be summarized as if it covers the full sample. Null medians are now recorded as `null` without NumPy empty-slice warnings.

Outputs: `data/forecast_intermediate/`, including the scored JSONL, split manifest, `forecast.json`, `robustness.json`, and fitted models. Rerun with:

```bash
.venv/bin/python pipeline/stage1_2_ingest_parse.py --output_dir data/forecast_intermediate/parsed --datasets lmsys wildchat hh_rlhf --scan_per_dataset 4000 --max_per_dataset 800 --min_ai_turns 6
.venv/bin/python pipeline/batch_score_v3.py --parsed_dir data/forecast_intermediate/parsed --output_dir data/forecast_intermediate/scored --skip_embeddings
.venv/bin/python pipeline/experiment_v5.py --scores data/forecast_intermediate/scored/scored_conversations.jsonl --output data/forecast_intermediate/results
```

Next experiment: evaluate on 2,000–5,000 eligible conversations with explicit per-source coverage and examine false positives and false negatives before changing model features. Preserve the current test result as exploratory; avoid tuning against it.

## Source confounding correction and larger evaluation

The intermediate corpus was reevaluated with train-derived dataset-only and dataset-plus-length baselines, within-dataset test metrics, per-conversation test predictions, a paired group-bootstrap AUC difference from dataset-only, and leave-one-dataset-out (LODO) tests. Results are in `data/forecast_intermediate/source_audit/`. The dataset-only AUC was 0.729, versus 0.724 for Random Forest. Random Forest minus dataset-only was -0.006 (95% group bootstrap interval -0.172 to 0.141). Thus the earlier pooled result gave no evidence of an improvement beyond source identity. LODO uses logistic regression, Random Forest and length-only models; the held-out source is absent from training and threshold selection. It uses its own training-derived cutoff for each held-out-source experiment, so labels and AUCs are not directly comparable across LODO rows.

The requested larger corpus was then collected separately with `--scan_per_dataset 20000 --max_per_dataset 3000 --min_ai_turns 6`. It contains 4,968 scored conversations: 1,241 LMSYS, 2,846 WildChat, and 881 HH-RLHF. Forecast eligibility left 2,782/934/1,144 train/validation/test conversations, with 141/46/71 positive labels. Results are in `data/forecast_large/results/`; `test_predictions.csv` contains identifiers, groups, target slopes, labels, and model probabilities, with no conversation text.

| Model | Pooled test ROC AUC | Average precision |
| --- | ---: | ---: |
| Dataset only | 0.621 | 0.090 |
| Dataset plus observed length | 0.642 | 0.093 |
| Prior | 0.500 | 0.062 |
| Logistic regression | 0.643 | 0.102 |
| Certainty only | 0.631 | 0.119 |
| Length only | 0.534 | 0.069 |
| Random Forest | 0.633 | 0.097 |
| XGBoost | 0.642 | 0.092 |
| GRU | 0.669 | 0.139 |

The largest paired AUC improvement over dataset-only is GRU: +0.047, with group bootstrap 95% interval -0.043 to 0.144. This does not establish improvement over source identity. Within-source GRU AUCs are 0.613 (HH-RLHF, 26 positives), 0.562 (LMSYS, 17 positives), and 0.678 (WildChat, 28 positives). LODO Random Forest AUCs are 0.503 holding out HH-RLHF, 0.596 holding out LMSYS, and 0.601 holding out WildChat. LODO logistic regression gives 0.545, 0.599, and 0.463 respectively. The source shift remains substantial.

The larger sample did not resolve the core generalization question. Analyze errors and source-specific label prevalence before further feature changes. Preserve this test result as an exploratory checkpoint. Ingestion currently requires six responses but 108 of 4,968 scored conversations were excluded from forecasting because a required certainty measurement was missing. A future collection pass can explicitly require measurable response content, with its added selection bias documented.

## Final prediction-level audit

The large test predictions contain 1,144 conversations and 71 positives. GRU minus dataset-plus-length ROC AUC is +0.02695, with a 2,000-draw paired group-bootstrap 95% interval of -0.0585 to 0.1065. The interval includes zero. At the validation-selected global threshold of 0.50, GRU has 38 true positives, 338 false positives, 33 false negatives, and 735 true negatives. Its precision is about 10.1% and recall about 53.5%.

The GRU's mean raw score is 56.2% for HH-RLHF, 48.2% for LMSYS, and 42.4% for WildChat, whereas observed prevalence is 12.0%, 6.6%, and 4.2%. These scores are poorly calibrated probabilities (pooled Brier score 0.231 versus 0.058 for dataset-only). They must not be presented as event probabilities or operational alerts. Calibration on validation data is future research; test labels must not be used to fit it.

GRU leave-one-dataset-out ROC AUC is 0.548 on HH-RLHF (77 positives), 0.627 on LMSYS (86), and 0.562 on WildChat (33). Each transfer run trains and selects its threshold on the other two sources and derives its own cutoff from that training subset. Source transfer remains limited.

The large test set overlaps the earlier exploratory intermediate corpus: 239 of 1,144 conversation IDs appeared there, including 35 previously in its test partition. This is not leakage within the large run, whose groups are partition-disjoint, but the large test is not a fresh confirmatory sample. A future confirmatory study must exclude previously examined groups before splitting.

PPAR remains sparse: 34/4,968 valid values (6/881 HH-RLHF, 18/1,241 LMSYS, 10/2,846 WildChat). No HH-RLHF paired metric comparison in this lexical-only forecasting corpus survived Holm correction. Semantic metrics were unavailable because embeddings were disabled. The descriptive corpus remains separate.

MLflow 3.18.1 was verified with a local SQLite backend on both a blocked pilot and an evaluated intermediate run. The command uses `MLFLOW_TRACKING_URI=sqlite:////absolute/path/to/data/forecast_intermediate/mlflow.db` and `--mlflow`. The environment snapshot is `requirements-v5-lock.txt`; it records this Mac's installed packages and is not a cross-platform lock. Docker Desktop 29.10.2 built the dashboard image successfully. A temporary localhost-only container with the large results mounted read-only returned health status `ok`, forecast status `evaluated` with 1,144 test conversations and GRU AUC 0.669, and a transfer report with all three sources. The verification container was stopped afterward.
