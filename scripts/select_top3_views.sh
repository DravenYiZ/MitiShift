#!/usr/bin/env bash
set -euo pipefail

BASELINE_SCORES="${BASELINE_SCORES:-results/view_scores/original.jsonl}"
VIEW_SCORE_DIR="${VIEW_SCORE_DIR:-results/view_scores/candidates}"
KNOWN_NONTRAINING_IDS="${KNOWN_NONTRAINING_IDS:-results/view_scores/known_nontraining_ids.json}"
OUTPUT="${OUTPUT:-results/view_scores/fpp_top3.json}"

python -m mitishift.calibration.fpp \
  --baseline-scores "${BASELINE_SCORES}" \
  --view-score-dir "${VIEW_SCORE_DIR}" \
  --known-nontraining-ids "${KNOWN_NONTRAINING_IDS}" \
  --top-k 3 \
  --output "${OUTPUT}"
