# Example Configs

Use these configs for smoke tests and for understanding the expected fields.
They expect a real local split at `data/booktection/`; the toy files under
`data/examples/` are schema examples only.

```bash
bash scripts/run_baseline.sh configs/examples/veilprobe_booktection_qwen_baseline.yaml veilprobe
bash scripts/run_mitishift.sh configs/examples/veilprobe_booktection_qwen_mitishift.yaml veilprobe
```

The DPDLLM examples use the same dataset layout and write outputs under `results/runs/`.
