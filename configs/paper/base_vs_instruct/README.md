# Base-vs-Instruct Comparison

This directory contains the controlled Qwen-family comparison from the paper.
The base-model config changes only the target checkpoint to `Qwen/Qwen2.5-7B`
and disables MitiShift correction, matching the baseline row in the paper table.

The instruct config keeps the same BookTection VeilProbe detector settings and
enables MitiShift with the paper hyperparameters:

```text
n_calib = 450
selected views = 3
tau = 0.95
shared_k_max = 16
strength / lambda = 0.9
```

Run both with:

```bash
bash scripts/reproduce_base_vs_instruct.sh
```
