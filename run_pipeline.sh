#!/usr/bin/env bash
# ============================================================
# run_pipeline.sh — full authority drift pipeline runner
# ============================================================
# Usage: bash run_pipeline.sh [--max_per_dataset N] [--skip_nli] [--skip_sbert] [--skip_lstm]
# ============================================================

set -e
cd "$(dirname "$0")"

MAX=5000
SKIP_NLI=""
SKIP_SBERT=""
SKIP_LSTM=""

for arg in "$@"; do
  case $arg in
    --max_per_dataset=*) MAX="${arg#*=}" ;;
    --skip_nli)          SKIP_NLI="--skip_nli" ;;
    --skip_sbert)        SKIP_SBERT="--skip_sbert" ;;
    --skip_lstm)         SKIP_LSTM="--skip_lstm" ;;
  esac
done

echo "========================================================"
echo " Authority Drift Pipeline"
echo " max_per_dataset = $MAX"
echo "========================================================"

echo ""
echo "▶ Stage 1-2: Data ingestion + parsing"
python3 pipeline/stage1_2_ingest_parse.py \
  --output_dir ./data/parsed \
  --max_per_dataset "$MAX"

echo ""
echo "▶ Stage 3: Feature extraction"
python3 pipeline/stage3_features_v2.py \
  --input_dir  ./data/parsed \
  --output_dir ./data/features \
  $SKIP_NLI

echo ""
echo "▶ Stage 4: Model training"
python3 pipeline/stage4_models_v2.py \
  --features_dir ./data/features \
  --model_dir    ./models \
  $SKIP_SBERT \
  $SKIP_LSTM

echo ""
echo "▶ Stage 5-6: Metrics + visualisation"
python3 pipeline/stage5_6_metrics_viz.py \
  --features_dir ./data/features \
  --model_dir    ./models \
  --output_dir   ./data/results

echo ""
echo "========================================================"
echo "✓ Pipeline complete!"
echo "  Parsed data  : ./data/parsed/"
echo "  Features     : ./data/features/"
echo "  Models       : ./models/"
echo "  Results/figs : ./data/results/"
echo "========================================================"

python3 pipeline/batch_score_v2.py --max_convs "$MAX"
