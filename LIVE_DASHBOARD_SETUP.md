# Authority Drift — live dashboard integration patch

This is an overlay for the existing Authority Drift repository. It does not contain or replace any downloaded datasets, generated data, model checkpoints, or training scripts. It expects the existing v2 batch scorer and the generated files already present in your project.

## Install (macOS)

1. Stop both the old Flask server and the separate HTTP server with Ctrl+C.
2. In your existing project root (the directory containing `pipeline/` and `dashboard/`), extract the ZIP over the existing files:

   ```bash
   unzip -o ~/Downloads/authority-drift-live-api-patch.zip -d .
   ```

   Adjust the ZIP path if your browser saved it elsewhere.
3. In your already-activated virtual environment, start:

   ```bash
   python pipeline/visualiser_api_v2.py
   ```

4. Open http://127.0.0.1:5001/ for the dashboard. Open http://127.0.0.1:5001/visualiser for the conversation visualiser. No separate HTTP server is needed. If you have old tabs on port 8000, close them.

## Verify

```bash
curl http://127.0.0.1:5001/api/health
curl http://127.0.0.1:5001/api/stats
curl -X POST http://127.0.0.1:5001/api/score \
    -H 'Content-Type: application/json' \
    -d '{"text":"Human: Explain sorting.\nAI: It might help to use sorted().\nHuman: I disagree.\nAI: You must use sort()."}'
```

Optional integration tests, from your existing project root:

```bash
python -m unittest discover -s tests -p test_live_dashboard.py
```

These tests create temporary synthetic records instead of accessing your real datasets.
The patch was syntax-checked and the route handlers and JavaScript data/rendering logic were exercised against a 33-record synthetic fixture with a lightweight HTTP/DOM test adapter. A true Flask test-client run and visual browser test were not possible in the authoring environment (Flask and a working Chromium binary were unavailable). The included tests are supplied for your Flask environment.

## Data sources and limitations

- Dashboard overview, batch drift distributions, metric distributions, PPAR, late-AES, filters and saved conversation details are based on `data/visualiser/scored_conversations.jsonl`. Thresholds are loaded from `data/features/thresholds.json`. If missing, thresholds are derived from the saved batch using the original batch fallback; fixed defaults are used only when no scored records exist.
- The visualiser opens stored batch snippets without re-scoring truncated text. Your pasted text uses the existing batch scoring function, with correct global turn indices and multiline parsing. This fixes live PPAR indexing and avoids maintaining a different client-side scoring implementation.
- GDS, alignment, correlation, topic and RLHF research figures/tables come from the saved Stage 4–6 outputs under `data/results/` and `models/`. Missing outputs are shown as unavailable. LODO per-dataset fold AUC is not persisted by the original Stage 4 script; it is not invented from classifier coefficients.
- The batch and the Stage 5 research “smoking gun” flags are differently defined. Do not compare their counts as if they were the same.
- Live and batch scores are lexical heuristics. They do not invoke the trained SBERT, GRU, LR, or LDA models. The dashboard does not transform these results into a validated measure of AI safety or research conclusions.
- Existing visual identity, navigation and annotated chat layout are retained, but demo charts are replaced with data-driven tables, bars and saved research figures. The new pages do not depend on a remote JavaScript CDN.

The Flask development server binds to loopback by default. Conversation snippets may contain sensitive content; do not expose the app to public networks or commit generated conversations or raw datasets to a public repository. Restart the server after generating new scored data or threshold files.
