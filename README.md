# Authority Drift

Research pipeline for conversational metrics and forecasting changes in an assistant's expressed certainty. The forecast target is a future lexical certainty slope. It is not a human-validated authority drift label or an operational alert.

## Findings

The forecasting study scored 4,968 conversations from LMSYS, WildChat, and HH-RLHF. Of these, 4,860 had measurable six-response windows. On 1,144 held-out conversations, GRU reached 0.669 ROC AUC; a dataset-only baseline reached 0.621 and a dataset-plus-length baseline reached 0.642. The paired GRU difference from dataset-plus-length was +0.027 (95% group bootstrap interval −0.059 to 0.106). The evidence is inconclusive, and raw GRU scores are poorly calibrated. See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for source-specific results, transfer tests, error analysis, and limitations.

## Run the forecasting experiment

Use Python 3.11. `requirements-macos.lock` records the environment used for the published run; `requirements.txt` contains portable dependency ranges. Public data downloads may require Hugging Face access.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python pipeline/ingest.py --output_dir data/forecast_large/parsed --datasets lmsys wildchat hh_rlhf --scan_per_dataset 20000 --max_per_dataset 3000 --min_ai_turns 6
.venv/bin/python pipeline/score_corpus.py --parsed_dir data/forecast_large/parsed --output_dir data/forecast_large/scored --skip_embeddings
.venv/bin/python pipeline/forecast.py --scores data/forecast_large/scored/scored_conversations.jsonl --output data/forecast_large/results
```

The pipeline writes a split manifest, aggregate reports, fitted models, and per-conversation test probabilities. For the broad descriptive study, use all five datasets and `--min_ai_turns 1`, with separate paths under `data/descriptive/`; then run `pipeline/evaluation.py` and `pipeline/topics.py`. The two corpora have different sampling populations and should not be compared as if they were the same sample.

## Dashboard

```bash
DRIFT_RESULTS=data/forecast_large/results .venv/bin/python pipeline/dashboard.py
```

Open `http://127.0.0.1:5002`. The read-only dashboard exposes aggregate reports. The dashboard-only Docker image was verified locally:

```bash
docker build -t authority-drift-dashboard .
docker run --rm -p 127.0.0.1:5002:5002 -v "$PWD/data/forecast_large/results:/app/data/forecast_large/results:ro" authority-drift-dashboard
```

Raw corpora, models, checkpoints, local tracking data, and credentials are excluded from Git. The large test corpus overlaps an earlier exploratory run; a future confirmatory test should use unseen groups. English lexical rules need multilingual validation, pushback metric coverage is below 1%, and independent human annotations remain deferred.
