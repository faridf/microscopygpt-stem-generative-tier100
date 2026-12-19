#!/usr/bin/env bash
# Reproduce the pure-generative STEM-FlowMM 5-fold result from the shipped checkpoints.
# Usage: ./reproduce.sh            (inference from checkpoints + packaging + evaluation)
#        TRAIN=1 ./reproduce.sh    (retrain all 5 folds from scratch first)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

# 1. Dataset (downloaded from Hugging Face, verified by SHA-256) and cached arrays
$PY scripts/download_data.py
$PY scripts/prepare_data.py

# 2. Inference from the five fold checkpoints (TRAIN=1 moves them aside so all folds are retrained)
if [ "${TRAIN:-0}" = "1" ]; then
  mkdir -p checkpoints_retrained_backup && mv checkpoints/fold*.pt checkpoints_retrained_backup/
fi
$PY src/run_5fold_pipeline.py --run-test --workers "${WORKERS:-6}"

# 3. Package the held-out predictions into the 7 official JARVIS-Leaderboard files
$PY src/make_jarvis_zips.py --preds runs/cv5/test_ens5_preds.json --out-dir runs/submission

# 4. Evaluate
echo "== Held-out test, raw predictions (N=352) =="
$PY src/eval_metrics.py --preds runs/cv5/test_ens5_preds.json --split test
echo "== Held-out test, packaged submission files =="
$PY scripts/evaluate_submission.py --submission-dir runs/submission
echo "== 5-fold out-of-fold (N=3,155) =="
$PY src/eval_metrics.py --preds runs/cv5/oof_all5.json --split train
