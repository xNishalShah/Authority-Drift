# Authority Drift: conversational research pipeline

An experimental pipeline for studying how human–AI conversations evolve and whether early lexical signals predict later changes in expressed certainty. It includes conversation ingestion, descriptive metrics, grouped evaluation, classical baselines, and a GRU. The forecast target is a future *lexical certainty slope*, not a human-validated authority-drift label.

## Research result

The V5.1 forecasting corpus contains 4,968 scored conversations from LMSYS, WildChat, and HH-RLHF. Of these, 4,860 had measurable six-response windows. On 1,144 held-out conversations, GRU reached 0.669 ROC AUC; a dataset-only baseline reached 0.621 and a dataset-plus-length baseline reached 0.642. GRU's paired AUC difference from dataset-plus-length was +0.027 (95% grouped bootstrap interval -0.059 to 0.106). The evidence does not establish an improvement beyond source identity and observed response length. GRU scores are poorly calibrated and should not be used as event probabilities or operational alerts.

The [experiment record](EXPERIMENT_V5_1.md) includes class balance, within-source results, transfer tests, errors, overlap with earlier experiments, and limitations. The descriptive corpus includes single-turn controls and is kept separate from the six-response forecasting corpus.

## Reproduce locally

Use Python 3.11 and install `requirements-v5.txt` in a virtual environment. `requirements-v5-lock.txt` is a snapshot of the tested macOS environment. Public data downloads may require access to Hugging Face.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-v5.txt
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python pipeline/stage1_2_ingest_parse.py --output_dir data/forecast_large/parsed --datasets lmsys wildchat hh_rlhf --scan_per_dataset 20000 --max_per_dataset 3000 --min_ai_turns 6
.venv/bin/python pipeline/batch_score_v3.py --parsed_dir data/forecast_large/parsed --output_dir data/forecast_large/scored --skip_embeddings
.venv/bin/python pipeline/experiment_v5.py --scores data/forecast_large/scored/scored_conversations.jsonl --output data/forecast_large/results
```

The deterministic group split, training cutoff, validation threshold, model results, per-conversation predictions, and leave-one-dataset-out report are written under `data/forecast_large/results/`. Corpus files, model weights, local MLflow data, and credentials are excluded from Git. See [README-v5.md](README-v5.md) for method details and [README-v4.md](README-v4.md) for the independent annotation workflow.

## Local dashboard and tracking

```bash
DRIFT_RESULTS=data/forecast_large/results .venv/bin/python pipeline/dashboard_v5.py
```

Open `http://127.0.0.1:5002`. The dashboard exposes aggregate JSON reports, not raw conversation text. For local tracking, install MLflow and set a SQLite URI, then add `--mlflow` to the experiment command. The dashboard-only Docker image was verified locally:

```bash
docker build -f Dockerfile.v5 -t authority-drift-v5 .
docker run --rm -p 127.0.0.1:5002:5002 -v "$PWD/data/forecast_large/results:/app/data/forecast_large/results:ro" authority-drift-v5
```

## Scope and limitations

Results are exploratory. The large test corpus overlaps an earlier exploratory run and is not an untouched confirmatory set. English lexical rules may not generalize to multilingual text. PPAR pushback coverage is under 1% in the forecasting corpus. Human annotation of unjustified authority escalation remains deferred. The project should be read as a careful measurement and evaluation study, not a validated detector.
