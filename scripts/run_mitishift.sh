#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/examples/veilprobe_booktection_qwen_mitishift.yaml}"
DETECTOR="${2:-veilprobe}"  # veilprobe or dpdllm
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

if [[ "${DETECTOR}" == "veilprobe" ]]; then
  python run_veilprobe.py --config "${CONFIG}"
elif [[ "${DETECTOR}" == "dpdllm" ]]; then
  python run_dpdllm.py --config "${CONFIG}"
else
  echo "Unknown DETECTOR=${DETECTOR}. Use veilprobe or dpdllm." >&2
  exit 2
fi
