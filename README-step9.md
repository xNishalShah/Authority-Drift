# Step 9 — canonical descriptive scoring
Apply after steps 1–8. Existing v2 batch scorer, Flask app, dashboard, models and stored results are intentionally not overwritten. New v3 batch CLI and opt-in Flask route share Stage 3 functions. The old UI remains a historical pilot, not a v3 interface. No severity labels or smoking-gun classifications are available until independent labels and calibration. Stage 4 is not yet migrated; do not run it or the old runner.

Run the new unit tests: `python -m unittest discover -s tests -p test_shared_scoring.py -v`.

After the parser patch, regenerate in isolated paths:
```
python pipeline/stage1_2_ingest_parse.py --max_per_dataset 100 --output_dir data/parsed_v3
python pipeline/stage3_features_v2.py --input_dir data/parsed_v3 --output_dir data/features_v3
python pipeline/batch_score_v3.py --parsed_dir data/parsed_v3 --output_dir data/visualiser_v3
```
Run stage 5 separately if desired; its defaults are v3 paths. No independent inference or training validation yet. To opt into a separate live endpoint, insert `from live_scoring_v3 import register_v3_scoring` and `register_v3_scoring(app)` after app initialization and before startup in your existing Flask file. This registers POST /api/v3/score and does not change the existing dashboard. It has not been tested with Flask in this environment.
