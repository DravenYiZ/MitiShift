# Reproducibility

This document describes the exact run order for the MitiShift experiments.

## Required inputs

Each run needs:

```text
members.jsonl
nonmembers.jsonl
config.yaml
target LLM checkpoint or API configuration
proxy/reference model configuration required by the selected baseline
```

Each dataset row should contain `id`, `text`, and `label`. Known non-training texts are rows with `label: 0`.

Paper-aligned MitiShift runs use `n_calib` or `calibration_size` = 450, Top-3 selected views, `tau` = 0.95, `shared_k_max` = 16, and correction `strength`/`lambda` = 0.9.

## Modular run order

1. Prepare dataset files under `data/<dataset_name>/`.
2. Run the baseline detector with `scripts/run_baseline.sh`.
3. Select ten candidate probing views with `scripts/select_candidate_views.sh`.
4. Write the candidates into a calibration-only config with `scripts/apply_candidate_views_to_config.py`.
5. Run the candidate config with `scripts/run_mitishift.sh`; this saves per-view features and score files without applying correction.
6. Rank the candidate views by FPP with `scripts/select_top3_views.sh`.
7. Write the Top-3 views into the final config with `scripts/apply_top3_views_to_config.py`.
8. Run MitiShift calibration and bounded linear correction with `scripts/run_mitishift.sh`.
9. Evaluate AUC, TPR@FPR, and FPP diagnostics with `scripts/run_eval.sh`.
10. Aggregate paper-table outputs with `scripts/reproduce_table_main.sh`.

Paper dataset preparation uses the single paper-aligned builder:

```bash
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_booktection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_arxivtection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_bookmia_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_wikimia_64.yaml
```

The builder follows benchmark-provided labels and writes only local dataset
JSONL files, not detector `runs/` outputs.

For the controlled Qwen base-vs-instruct comparison, run:

```bash
bash scripts/reproduce_base_vs_instruct.sh
```

## Baseline outputs

```text
generated/input_texts.jsonl
pairs/pairs_original.jsonl
pairs/pairs_perturbed.jsonl        VeilProbe only
features/features.jsonl
features/features_meta.json
features/critical_dims.json        VeilProbe only
ground_truth.json
classifier/metrics.json
classifier/predictions.jsonl
config_resolved.yaml
run_manifest.json
```

`classifier/metrics.json` contains AUC and TPR@FPR. `classifier/predictions.jsonl` contains per-sample scores.

## MitiShift outputs

```text
mitishift/calibration/trainneg_ids.json
mitishift/calibration/manifest.json
mitishift/calibration/<view_name>/features/features.jsonl
mitishift/calibration/scores/original.jsonl
mitishift/calibration/scores/<view_name>.jsonl
mitishift/fpp_by_view.json
mitishift/selected_views.json
mitishift/shift_sample_matrix.npz
mitishift/shift_matrix_meta.json
mitishift/P_final.npz
mitishift/fit_metrics.json
mitishift/gate_metrics.json
mitishift/features_corrected.jsonl
mitishift/metrics_corrected.json
mitishift/classifier/predictions.jsonl
```

## FPP definition

For a known non-training text, MitiShift computes:

```text
max(0, q_view - q_original)
```

The view-level FPP is the mean of this quantity over known non-training calibration texts. These positive score shifts weight feature deltas in the shift sample matrix:

```text
h_s,e = max(0, q_s,e - q_s,0) * (z_s,e - z_s,0)
```

The nonzero rows form `S`, and the right singular vectors of `S` form the shared-shift basis.

## Completeness checks

A baseline run is complete when these files exist:

```text
config_resolved.yaml
ground_truth.json
features/features.jsonl
classifier/metrics.json
classifier/predictions.jsonl
```

A MitiShift run is complete when these additional files exist:

```text
mitishift/P_final.npz
mitishift/shift_sample_matrix.npz
mitishift/fpp_by_view.json
mitishift/features_corrected.jsonl
mitishift/metrics_corrected.json
mitishift/classifier/predictions.jsonl
```

## Common issues

**Model access errors.** Confirm Hugging Face access, local cache location, and `trust_remote_code` settings.

**CUDA out of memory.** Reduce `sampling.batch_size`, `features.encode_batch_size`, or mapper/classifier batch sizes. Use `CUDA_VISIBLE_DEVICES` to control GPU placement.

**Dataset files not found.** Ensure the config `dataset.storage_dir` points to a directory containing `members.jsonl` and `nonmembers.jsonl`.

**Missing corrected predictions.** Corrected predictions are written under `mitishift/classifier/predictions.jsonl`.

**Calibration cache mismatch.** Re-run with `force_recalibrate: true` or use a new `run.name` when model, dataset, view, or feature settings change.
