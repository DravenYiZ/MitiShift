# Paper-alignment changes

This release aligns the repository with the MitiShift paper method.

## Main algorithm

The primary correction path now implements the paper's score-weighted shift matrix:

```text
h_s,e = max(0, q_s,e - q_s,0) * (z_s,e - z_s,0)
```

Rows are stacked into `S`, the right singular vectors of `S` define the shared-shift basis, and the correction matrix is:

```text
M = I - lambda * B B^T
```

Reviewer-facing configs now use the paper appendix hyperparameters consistently:
450 known non-training calibration texts, Top-3 selected views, `tau=0.95`,
`shared_k_max=16`, and `lambda=0.9`.

The corrected feature path writes `mitishift/features_corrected.jsonl` and trains the same classifier recipe under `mitishift/classifier/`.

## View-selection workflow

The repository supports the modular paper workflow:

1. select 10 dataset-aware candidate probing views;
2. run those views in calibration-only mode;
3. rank the 10 views by FPP;
4. write the Top-3 views into the final correction config;
5. run MitiShift correction and evaluation.

New helper scripts:

```text
scripts/apply_candidate_views_to_config.py
scripts/apply_top3_views_to_config.py
scripts/reproduce_base_vs_instruct.sh
```

## Dataset preparation

Dataset preparation has been narrowed to the four benchmarks used in the
paper. `scripts/data_prep/prepare_paper_dataset.py` consumes the four configs
under `configs/paper/dataset/` and writes only `members.jsonl`,
`nonmembers.jsonl`, and `dataset_meta.json`.

Removed legacy dataset builders for alternate temporal proxy splits, snapshot
builders, inspection-only helpers, and generated `runs/` inputs.

## Reviewer-facing artifacts

A completed MitiShift run writes:

```text
mitishift/fpp_by_view.json
mitishift/selected_views.json
mitishift/shift_sample_matrix.npz
mitishift/shift_matrix_meta.json
mitishift/P_final.npz
mitishift/features_corrected.jsonl
mitishift/metrics_corrected.json
mitishift/classifier/predictions.jsonl
```

## Terminology cleanup

Repository paths, configs, scripts, and output files now use MitiShift terminology consistently. Removed legacy method names and legacy output names from the reviewer-facing code path.
