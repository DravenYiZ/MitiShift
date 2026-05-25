#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-booktection}"
VIEW_BANK="${VIEW_BANK:-expanded_view_bank_for_selector.json}"
OUTPUT="${OUTPUT:-results/views/${DATASET}_candidate_views.json}"

python -m mitishift.views.select_candidates \
  --dataset "${DATASET}" \
  --view-bank "${VIEW_BANK}" \
  --top-k 10 \
  --output "${OUTPUT}"
