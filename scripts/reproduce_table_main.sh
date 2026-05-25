#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="${1:-configs/paper/veilprobe}"
DETECTOR="${DETECTOR:-veilprobe}"
TABLE_DIR="${TABLE_DIR:-results/tables}"
mkdir -p "${TABLE_DIR}"

for CONFIG in "${CONFIG_DIR}"/*.yaml; do
  NAME="$(basename "${CONFIG}" .yaml)"
  echo "[MitiShift] running ${NAME}"
  if [[ "${DETECTOR}" == "dpdllm" || "${CONFIG_DIR}" == *"dpdllm"* ]]; then
    python run_dpdllm.py --config "${CONFIG}"
  else
    python run_veilprobe.py --config "${CONFIG}"
  fi
done

python -m mitishift.metrics.collect_table \
  --runs-root results/runs \
  --output "${TABLE_DIR}/main_table_summary.json"
