#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:-results/runs/veilprobe_booktection_qwen_mitishift}"
FPR_TARGET="${FPR_TARGET:-0.05}"

BASE_PRED="${RUN_DIR}/classifier/predictions.jsonl"
VEIL_CORR_PRED="${RUN_DIR}/mitishift/classifier/predictions.jsonl"
DPDLLM_CORR_PRED="${RUN_DIR}/mitishift/classifier/predictions.jsonl"
OUT="${RUN_DIR}/evaluation_summary.json"

CORR_ARG=()
if [[ -f "${VEIL_CORR_PRED}" ]]; then
  CORR_ARG=(--corrected-predictions "${VEIL_CORR_PRED}")
elif [[ -f "${DPDLLM_CORR_PRED}" ]]; then
  CORR_ARG=(--corrected-predictions "${DPDLLM_CORR_PRED}")
fi

python -m mitishift.metrics.evaluate \
  --predictions "${BASE_PRED}" \
  "${CORR_ARG[@]}" \
  --fpr-target "${FPR_TARGET}" \
  --output "${OUT}"
