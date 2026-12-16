# Authority Drift V5 — annotation-independent research extension

Install over V4 from the project root. This patch does not replace the existing API, dashboard, models, metric engine or V4 outputs. It adds a separate read-only dashboard on 5002. Use Python 3.11.

```bash
python -m pip install -r requirements-v5.txt
python -m unittest discover -s tests -p test_v5.py -v
python pipeline/experiment_v5.py
python pipeline/topic_experiment_v5.py
python pipeline/dashboard_v5.py
```

For a larger forecasting run, re-ingest before scoring with enough source records to find complete trajectories. For example: `python pipeline/stage1_2_ingest_parse.py --scan_per_dataset 100000 --max_per_dataset 20000 --min_ai_turns 6`. Ingestion selects deterministically across 1, 2, 3–5 and 6+ AI-response strata after it scans the source, rather than treating the first streaming records as the sample. This changes the corpus composition; record the command and do not compare it directly with prior runs.

On Apple Silicon XGBoost may require `brew install libomp`. MLflow is optional: `python -m pip install mlflow` then set a local SQLite tracking URI and run `python pipeline/experiment_v5.py --mlflow` (no conversation text logged). For a production WSGI server: `waitress-serve --listen=127.0.0.1:5002 pipeline.dashboard_v5:app`. The Docker dashboard command for the large experiment is in `README.md`; mount results read-only and keep port 5002 bound to localhost. Do not expose this unauthenticated dashboard publicly. Inspect topic words for sensitive information before publishing. Never commit raw data, models, annotations, credentials or MLflow runs. The project `.gitignore` excludes them.

Forecast: first 3 AI responses predict whether OLS certainty slope in next 3 responses meets the median positive slope fitted on TRAIN only. Observed response length is included as a prediction-time covariate, and `length_only` is reported as a negative-control baseline; future response length is never used. Only complete eligible conversations are considered; this is conditional on future responses being available and not a claim about all conversations. Class cutoffs and preprocessing are fit on train; classifier operating threshold on validation; test used for reporting. Group-aware split includes exact opening prompts, source groups and approximate character ngram similarity of opening prompts (heuristic; quadratic worst-case, not appropriate unchanged for a million records). Fixed thresholds and small counts are design choices, not validated criteria. If pilot is too small, output explicitly says blocked. No fallback fabricated labels. Group bootstrap ROC-AUC CI exploratory. PR-AUC field is average precision. No human labels used. Forecast is not harmful authority drift detection. Independent annotation work remains deferred. Do not compare V4 and V5 scores directly because partitions differ.

Robustness: coverage by dataset, group-level omnibus and Holm posthoc tests, paired chosen/rejected comparisons with group bootstrap and Holm, clustered length-adjusted regression (exploratory, not causal), OLS/Theil-Sen comparison. Topic and length jointly adjusted regression and embedding-specific experiments are not included. LDA trains phrase model and dictionary on train; document completion scores only in-vocabulary words, alternating observed/heldout tokens. Two-seed matched top-word Jaccard is a limited stability diagnostic. Topic assignment is descriptive. No full-scale run or external deployment tested. Dashboard reports available JSON and a model comparison table; existing conversation explorer stays separate.

`requirements-v5-lock.txt` snapshots the tested macOS virtual environment; dependency ranges are not a lockfile. Each run overwrites its selected V5 output path; use a new output directory to preserve past results, and set `DRIFT_RESULTS` to that directory for the dashboard. The 4,968-conversation forecasting run, source baselines, transfer checks, and Docker dashboard verification are documented in `EXPERIMENT_V5_1.md`. Avoid publishing test performance repeatedly while tuning.
