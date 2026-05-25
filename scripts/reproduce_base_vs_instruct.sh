#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="${CONFIG_DIR:-configs/paper/base_vs_instruct}"
TABLE_DIR="${TABLE_DIR:-results/tables}"
mkdir -p "${TABLE_DIR}"

for CONFIG in \
  "${CONFIG_DIR}/veilprobe_qwen2p5_7b_base_booktection.yaml" \
  "${CONFIG_DIR}/veilprobe_qwen2p5_7b_instruct_booktection_mitishift.yaml"; do
  NAME="$(basename "${CONFIG}" .yaml)"
  echo "[MitiShift] running base-vs-instruct ${NAME}"
  python run_veilprobe.py --config "${CONFIG}"
done

python -m mitishift.metrics.collect_table \
  --runs-root results/runs \
  --output "${TABLE_DIR}/base_vs_instruct_summary.json"
