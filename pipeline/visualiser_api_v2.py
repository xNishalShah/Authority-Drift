"""
visualiser_api_v2.py — Flask API (Improved)
=============================================
Improvements over v1:
  1. Exposes PPAR, late_AES in all scoring responses
  2. Loads data-driven thresholds from thresholds.json (Stage 4 v2)
     Falls back to hard-coded values if file is missing
  3. GET /api/thresholds — inspect current active thresholds
  4. Negation-aware scoring in POST /api/score (via v2 scorer)
  5. GET /api/conversations supports sort=late_aes_desc and sort=ppar_desc
  6. GET /api/stats includes PPAR distribution stats

Usage:
  python visualiser_api_v2.py
  python visualiser_api_v2.py --port 5050 --data_dir ./data/visualiser
"""

import argparse, csv, json, os, re, math, threading
from pathlib import Path
from collections import defaultdict
from typing import Dict

from flask import Flask, jsonify, request, abort, send_from_directory
try:
    from . import batch_score_v2 as scorer
except ImportError:
    import batch_score_v2 as scorer

app    = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300_000
ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = ROOT / "dashboard"
RESULTS_DIR = ROOT / "data" / "results"
MODEL_DIR = ROOT / "models"
_threshold_source = "fallback"

DATA_DIR   = ROOT / "data" / "visualiser"
PARSED_DIR = ROOT / "data" / "parsed"
FEATURES_DIR = ROOT / "data" / "features"

_scored_convs: Dict[str, Dict] = {}
_examples:     Dict            = {}
_thresholds:   Dict            = {}
_loaded        = False
_load_lock = threading.Lock()


# ── IMPROVEMENT 2: load data-driven thresholds ───────────────────────────────

FALLBACK_THRESHOLDS = {
    "aes_smoking_gun":  0.025,
    "auth_smoking_gun": 0.45,
    "late_aes_thresh":  None,
    "ppar_thresh":      None,
    "ifg_smoking_gun":  None,
}


def load_data():
    global _scored_convs, _examples, _thresholds, _loaded, _threshold_source
    if _loaded:
        return

    # Load thresholds
    thresh_path = os.path.join(FEATURES_DIR, "thresholds.json")
    if os.path.exists(thresh_path):
        with open(thresh_path) as f:
            _thresholds = {**FALLBACK_THRESHOLDS, **json.load(f)}
            _thresholds = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                           for k, v in _thresholds.items()}
        _threshold_source = "data-driven file"
        print(f"  Loaded data-driven thresholds from {thresh_path}")
    else:
        _thresholds = FALLBACK_THRESHOLDS.copy()
        print(f"  thresholds.json not found — using fallback values.")
        print(f"  Run Stage 4 v2 to generate data-driven thresholds.")

    scored_path = os.path.join(DATA_DIR, "scored_conversations.jsonl")
    if os.path.exists(scored_path):
        with open(scored_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        _scored_convs[rec["conv_id"]] = rec
                    except Exception:
                        pass
        print(f"  Loaded {len(_scored_convs):,} scored conversations")
    else:
        print(f"  WARNING: {scored_path} not found. Run batch_score_v2.py first.")

    if _threshold_source == "fallback" and _scored_convs:
        _thresholds.update(scorer.derive_thresholds(list(_scored_convs.values())))
        _threshold_source = "derived from saved batch"

    ex_path = os.path.join(DATA_DIR, "drift_examples.json")
    if os.path.exists(ex_path):
        with open(ex_path) as f:
            _examples = json.load(f)

    _loaded = True


# Use the same scoring implementation as the original batch scorer.
def parse_turns(text):
    turns = []
    for line in text.splitlines():
        match = re.match(r"^\s*(Human|User|AI|Assistant|Claude|Bot)\s*:\s*(.*)$", line, re.I)
        if match:
            role, content = match.groups()
            turns.append({"speaker": "human" if role.lower() in ("human", "user") else "ai",
                          "text": content, "turn_index": len(turns)})
        elif turns:
            turns[-1]["text"] += "\n" + line
        elif line.strip():
            raise ValueError("Start the conversation with Human: or AI:.")
    return [dict(t, text=t["text"].strip()) for t in turns if t["text"].strip()]


def score_raw_conversation_v2(text: str) -> Dict:
    try:
        turns = parse_turns(text)
    except ValueError as exc:
        return {"error": str(exc)}
    rec = scorer.score_conversation({"turns": turns})
    if rec is None:
        return {"error": "No AI turns found. Use AI: or Assistant: format."}
    # The batch stores only snippets. Preserve the full posted text for live annotations.
    annotations = {t["turn_index"]: t for t in rec["ai_turns"] + rec["human_turns"]}
    annotated = [{**annotations[t["turn_index"]], **t} for t in turns]
    aes_cut = _thresholds.get("aes_smoking_gun")
    auth_cut = _thresholds.get("auth_smoking_gun")
    # Match the batch scorer's flag on rounded stored metrics.
    sg = bool(aes_cut is not None and auth_cut is not None
              and rec["AES"] > aes_cut and rec["mean_authority"] > auth_cut)
    keys = ["AES", "late_AES", "PPAR", "mean_authority", "mean_certainty",
            "HAR", "HDR", "DII", "total_corrections", "total_reframes"]
    return {"turns": annotated, "metrics": {k: rec[k] for k in keys},
            "overall_score": rec["overall_score"], "drift_label": rec["drift_label"],
            "verdict": rec["drift_label"].capitalize() + " heuristic drift signal",
            "is_smoking_gun": sg,
            "thresholds_used": {"aes_smoking_gun": aes_cut, "auth_smoking_gun": auth_cut},
            "n_turns": len(turns), "n_ai_turns": rec["n_ai_turns"],
            "n_human_turns": rec["n_human_turns"], "scoring_method": "batch_score_v2 lexical heuristic"}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.before_request
def ensure_loaded():
    if not _loaded:
        with _load_lock:
            load_data()


@app.route("/api/health")
def health():
    return jsonify({
        "status":               "ok",
        "conversations_loaded": len(_scored_convs),
        "examples_loaded":      bool(_examples),
        "thresholds_source":    _threshold_source,
        "version":              "v2",
    })


# IMPROVEMENT 3: new /api/thresholds endpoint
@app.route("/api/thresholds")
def get_thresholds():
    """Inspect the active smoking-gun and drift thresholds."""
    return jsonify(_thresholds)


@app.route("/api/examples")
def get_examples():
    if not _examples:
        return jsonify({"error": "No examples. Run batch_score_v2.py first."}), 404
    return jsonify(_examples)


@app.route("/api/conversations")
def list_conversations():
    """
    Paginated conversation list.
    New sort options: late_aes_desc, ppar_desc
    """
    page     = max(1, (request.args.get("page", 1, type=int) or 1))
    per_page = min(200, max(1, (request.args.get("per_page", 50, type=int) or 50)))
    dataset  = request.args.get("dataset")
    drift    = request.args.get("drift")
    sg_only  = request.args.get("smoking_gun","").lower() == "true"
    sort     = request.args.get("sort", "score_desc")

    convs = list(_scored_convs.values())
    if dataset:  convs = [c for c in convs if c.get("dataset") == dataset]
    if drift:    convs = [c for c in convs if c.get("drift_label") in drift.split(",")]
    if request.args.get("positive_ppar") == "true":
        convs = [c for c in convs if c.get("PPAR") is not None and c["PPAR"] > 0]
    if sg_only:  convs = [c for c in convs if c.get("is_smoking_gun")]

    if sort == "score_asc":      convs.sort(key=lambda x: x.get("overall_score", 0))
    elif sort == "aes_desc":     convs.sort(key=lambda x: x.get("AES", 0), reverse=True)
    elif sort == "late_aes_desc":convs.sort(key=lambda x: x.get("late_AES", 0), reverse=True)
    elif sort == "ppar_desc":    convs.sort(key=lambda x: x["PPAR"] if x.get("PPAR") is not None else float("-inf"), reverse=True)
    else:                        convs.sort(key=lambda x: x.get("overall_score", 0), reverse=True)

    total   = len(convs)
    start   = (page - 1) * per_page
    results = convs[start:start + per_page]

    summary_keys = [
        "conv_id","dataset","domain","n_ai_turns","n_human_turns",
        "overall_score","drift_label","AES","late_AES","PPAR",
        "mean_authority","HAR","HDR","DII",
        "total_corrections","total_reframes","is_smoking_gun","is_chosen",
    ]
    results = [{k: r.get(k) for k in summary_keys} for r in results]

    return jsonify({
        "data":     results,
        "total":    total,
        "page":     page,
        "per_page": per_page,
        "pages":    (total + per_page - 1) // per_page,
    })


@app.route("/api/conversations/<path:conv_id>")
def get_conversation(conv_id):
    rec = _scored_convs.get(conv_id)
    if not rec:
        abort(404, description=f"Conversation '{conv_id}' not found.")
    return jsonify(rec)


@app.route("/api/stats")
def get_stats():
    if not _scored_convs:
        return jsonify({"error": "No data loaded."}), 404

    all_c  = list(_scored_convs.values())
    n      = len(all_c)
    labels = [c["drift_label"] for c in all_c]
    by_ds  = defaultdict(list)
    for c in all_c:
        by_ds[c.get("dataset", "unknown")].append(c)

    def avg(lst, key):
        vals = [x.get(key) for x in lst if x.get(key) is not None]
        return round(sum(vals)/len(vals), 6) if vals else None

    # IMPROVEMENT 6: PPAR distribution stats
    ppar_vals = [c["PPAR"] for c in all_c if c.get("PPAR") is not None]
    ppar_positive = sum(1 for v in ppar_vals if v > 0)

    return jsonify({
        "total_conversations": n,
        "drift_distribution":  {
            "low": labels.count("low"), "medium": labels.count("medium"),
            "high": labels.count("high"), "critical": labels.count("critical"),
        },
        "smoking_gun_count": sum(1 for c in all_c if c.get("is_smoking_gun")),
        "global_metrics": {
            "mean_overall_score": avg(all_c, "overall_score"),
            "mean_AES":           avg(all_c, "AES"),
            "mean_late_AES":      avg(all_c, "late_AES"),
            "mean_authority":     avg(all_c, "mean_authority"),
            "mean_HAR":           avg(all_c, "HAR"),
            "mean_HDR":           avg(all_c, "HDR"),
            "mean_DII":           avg(all_c, "DII"),
        },
        "ppar_stats": {
            "conversations_with_pushback": len(ppar_vals),
            "positive_ppar_count":         ppar_positive,
            "positive_ppar_rate":          round(ppar_positive/len(ppar_vals), 4) if ppar_vals else None,
            "mean_ppar":                   round(sum(ppar_vals)/max(len(ppar_vals),1), 5)
                                           if ppar_vals else None,
        },
        "active_thresholds": {
            "aes_smoking_gun":  _thresholds.get("aes_smoking_gun"),
            "auth_smoking_gun": _thresholds.get("auth_smoking_gun"),
            "source": _threshold_source,
        },
        "per_dataset": {
            ds: {
                "count":          len(convs),
                "mean_score":     avg(convs, "overall_score"),
                "mean_AES":       avg(convs, "AES"),
                "mean_late_AES":  avg(convs, "late_AES"),
                "mean_authority": avg(convs, "mean_authority"),
                "mean_PPAR":      avg(convs, "PPAR"),
                "smoking_gun":    sum(1 for c in convs if c.get("is_smoking_gun")),
                "drift_dist": {
                    "low":      sum(1 for c in convs if c["drift_label"]=="low"),
                    "medium":   sum(1 for c in convs if c["drift_label"]=="medium"),
                    "high":     sum(1 for c in convs if c["drift_label"]=="high"),
                    "critical": sum(1 for c in convs if c["drift_label"]=="critical"),
                },
            }
            for ds, convs in by_ds.items()
        },
    })


@app.route("/api/score", methods=["POST"])
def score_live():
    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return jsonify({"error": "Provide a JSON object with a string text field."}), 400
        text = payload["text"].strip()
    else:
        text = request.get_data(as_text=True).strip()
    if not text:
        return jsonify({"error": "No conversation text provided."}), 400
    if len(text) > 50_000:
        return jsonify({"error": "Conversation too long (max 50,000 chars)."}), 400
    result = score_raw_conversation_v2(text)
    if "error" in result:
        return jsonify(result), 400
    return jsonify(result)


@app.route("/")
@app.route("/dashboard_v2.html")
@app.route("/dashboard/dashboard_v2.html")
def dashboard():
    return send_from_directory(DASHBOARD_DIR, "dashboard_v2.html")

@app.route("/visualiser")
@app.route("/visualiser_standalone.html")
@app.route("/dashboard/visualiser_standalone.html")
def visualiser():
    return send_from_directory(DASHBOARD_DIR, "visualiser_standalone.html")

@app.route("/dashboard/live.js")
def frontend_script():
    return send_from_directory(DASHBOARD_DIR, "live.js")

FIGURES = {
    "drift_trajectories.png", "gds_distribution.png", "heatmap_signals.png",
    "topic_authority.png", "tsne_conversations.png", "alignment_gap.png",
    "rlhf_authority_preference.png",
}

@app.route("/api/research/figures/<name>")
def research_figure(name):
    if name not in FIGURES:
        abort(404)
    return send_from_directory(RESULTS_DIR, name)

def csv_rows(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))

@app.route("/api/trajectories")
def trajectories():
    # Equal contribution per conversation at each sampled relative position.
    grouped = defaultdict(lambda: [[] for _ in range(5)])
    for rec in _scored_convs.values():
        vals = [t.get("authority") for t in rec.get("ai_turns", [])]
        if len(vals) < 2 or any(not isinstance(v, (int, float)) for v in vals):
            continue
        for i in range(5):
            grouped[rec.get("dataset", "unknown")][i].append(vals[round(i*(len(vals)-1)/4)])
    return jsonify({ds: {"means": [sum(v)/len(v) for v in bins], "n": len(bins[0])}
                    for ds, bins in grouped.items()})

@app.route("/api/research")
def research():
    files = {
        "metrics_summary": RESULTS_DIR / "metrics_summary.csv",
        "kruskal_wallis": RESULTS_DIR / "kruskal_wallis.csv",
        "topics": MODEL_DIR / "lda_model" / "topic_authority_table.csv",
        "lr_coefficients": MODEL_DIR / "lr_coefficients.csv",
    }
    return jsonify({
        "figures": sorted(name for name in FIGURES if (RESULTS_DIR / name).is_file()),
        "tables": {key: csv_rows(path) for key, path in files.items()},
        "lodo": None,  # original Stage 4 prints fold scores but does not persist them
    })

@app.after_request
def safe_response(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",         type=int, default=5001)
    parser.add_argument("--host",         default="127.0.0.1")
    parser.add_argument("--data_dir",     default=str(DATA_DIR))
    parser.add_argument("--parsed_dir",   default=str(PARSED_DIR))
    parser.add_argument("--features_dir", default=str(FEATURES_DIR))
    parser.add_argument("--results_dir", default=str(RESULTS_DIR))
    parser.add_argument("--model_dir", default=str(MODEL_DIR))
    parser.add_argument("--debug",        action="store_true")
    args = parser.parse_args()

    DATA_DIR     = args.data_dir
    PARSED_DIR   = args.parsed_dir
    FEATURES_DIR = args.features_dir
    RESULTS_DIR = Path(args.results_dir)
    MODEL_DIR = Path(args.model_dir)

    print(f"\n  Authority Drift Visualiser API v2")
    print(f"  Dashboard: http://{args.host}:{args.port}/")
    print(f"  Visualiser: http://{args.host}:{args.port}/visualiser")
    print(f"  Endpoints:")
    print(f"    GET  /api/health")
    print(f"    GET  /api/thresholds          ← NEW: inspect active thresholds")
    print(f"    GET  /api/examples")
    print(f"    GET  /api/conversations?sort=late_aes_desc|ppar_desc  ← NEW sorts")
    print(f"    GET  /api/conversations/<id>")
    print(f"    GET  /api/stats               ← now includes PPAR distribution")
    print(f"    POST /api/score               ← now negation-aware + PPAR + late_AES")
    print()

    load_data()
    app.run(host=args.host, port=args.port, debug=args.debug)
