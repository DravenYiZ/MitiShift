# Results

Local runs write outputs under:

```text
results/runs/<run_name>/
```

This directory is ignored by git because it contains generated text, membership features, classifier checkpoints, and calibration artifacts.

Important files to inspect after a run:

```text
classifier/metrics.json
classifier/predictions.jsonl
mitishift/metrics_corrected.json
mitishift/fit_metrics.json
mitishift/fpp_by_view.json
mitishift/shift_matrix_meta.json
mitishift/calibration/manifest.json
```
