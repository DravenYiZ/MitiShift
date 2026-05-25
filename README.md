# MitiShift

MitiShift mitigates harmful post-training shift for feature-based black-box data contamination detection. It calibrates score-inflating membership-feature shifts on known non-training texts and applies a bounded linear correction before classification.

This repository accompanies **MitiShift: Mitigating Harmful Post-Training Shift for Black-Box Data Contamination Detection in LLMs**. It contains VeilProbe and DPDLLM baselines, dataset-aware probing-view candidate selection, false-positive pressure (FPP) based Top-3 view selection, score-weighted SVD correction, and evaluation utilities.

## Repository layout

```text
src/llm_audit/              Baseline pipelines and detector-specific integration code
src/llm_audit/mitishift/    MitiShift integration for VeilProbe features
src/llm_audit/dpdllm/       DPDLLM baseline and MitiShift integration
src/mitishift/              Reviewer-facing MitiShift utilities
configs/examples/           Compact config templates for small local checks
configs/paper/              Paper-run config templates
scripts/                    Entry points for baseline, view selection, correction, evaluation, and tables
data/                       Dataset instructions and tiny examples
results/                    Local run outputs
docs/                       Method, reproducibility, and paper-alignment notes
```

## Installation

```bash
conda env create -f environment.yml
conda activate mitishift
pip install -e .
```

The paper experiments use Hugging Face checkpoints such as Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and DeepSeek-R1-Distill-Qwen-7B. Configure local model access, GPU placement, and cache paths before running full experiments.

## Data format

Place benchmark files under `data/<dataset_name>/`:

```text
members.jsonl
nonmembers.jsonl
```

Each row should contain at least:

```json
{"id": "sample_id", "text": "text to audit", "label": 1}
```

Use `label: 1` for member texts and `label: 0` for known non-training texts. The paper release keeps one dataset-preparation entry point for the four paper benchmarks:

```bash
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_booktection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_arxivtection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_bookmia_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_wikimia_64.yaml
```

These configs export benchmark-provided member/non-training labels into the local JSONL format. They do not generate Qwen-specific temporal proxy splits or `runs/` artifacts.

The repository includes only tiny toy JSONL files under `data/examples/` to show the row schema. They are not large enough to reproduce detector metrics. Before running any config, prepare or place a real benchmark split under that config's `dataset.storage_dir`. The example BookTection configs use `data/booktection/`; the paper BookTection configs use `data/booktection_paper_128_1000/`.

## Quick start

The commands below assume the dataset named in the config already exists locally and that the requested Hugging Face models are accessible.

Run a VeilProbe baseline:

```bash
bash scripts/run_baseline.sh configs/examples/veilprobe_booktection_qwen_baseline.yaml veilprobe
```

Run MitiShift with selected probing views already written in the config:

```bash
bash scripts/run_mitishift.sh configs/examples/veilprobe_booktection_qwen_mitishift.yaml veilprobe
```

Evaluate a run:

```bash
bash scripts/run_eval.sh results/runs/veilprobe_booktection_qwen_mitishift
```

## Paper workflow

The paper workflow is modular. This is intentional because candidate-view construction and FPP ranking are reusable across detectors and runs. The committed paper configs already contain the selected Top-3 views used by the release; rerun the modular view-selection steps when you want to regenerate those views from scratch.

1. Run the original feature-based detector until baseline features and baseline classifier scores are available.
2. Select 10 dataset-aware candidate probing views from the approximately 100-view bank.
3. Run the detector on the 10 candidate views for known non-training calibration texts and compute FPP.
4. Select the Top-3 highest-FPP views.
5. Write these Top-3 views into `mitishift_correction.views` in the run config.
6. Run MitiShift correction. The code computes score-weighted shift rows, builds the shared-shift basis with SVD, applies bounded linear correction to original-format features, and trains the same classifier recipe on corrected features.

Paper configs use the hyperparameters reported in the appendix: `n_calib`/`calibration_size` = 450, Top-3 selected views, `tau` = 0.95, `shared_k_max` = 16, and `strength`/`lambda` = 0.9.

Candidate selection:

```bash
bash scripts/select_candidate_views.sh booktection
```

Write the 10 candidates into a calibration-only config:

```bash
python scripts/apply_candidate_views_to_config.py \
  --config configs/examples/veilprobe_booktection_qwen_mitishift.yaml \
  --candidate-views results/views/booktection_candidate_views.json \
  --output results/configs/veilprobe_booktection_qwen_candidates.yaml

bash scripts/run_mitishift.sh results/configs/veilprobe_booktection_qwen_candidates.yaml veilprobe
```

FPP ranking from the calibration scores produced by the candidate run:

```bash
BASELINE_SCORES=results/runs/<candidate_run>/mitishift/calibration/scores/original.jsonl \
VIEW_SCORE_DIR=results/runs/<candidate_run>/mitishift/calibration/scores \
KNOWN_NONTRAINING_IDS=results/runs/<candidate_run>/mitishift/calibration/trainneg_ids.json \
OUTPUT=results/view_scores/fpp_top3.json \
  bash scripts/select_top3_views.sh
```

Write Top-3 views into a final correction config:

```bash
python scripts/apply_top3_views_to_config.py \
  --config configs/examples/veilprobe_booktection_qwen_mitishift.yaml \
  --candidate-views results/views/booktection_candidate_views.json \
  --fpp-top3 results/view_scores/fpp_top3.json \
  --output results/configs/veilprobe_booktection_qwen_mitishift_top3.yaml
```

Run correction with the Top-3 config:

```bash
bash scripts/run_mitishift.sh results/configs/veilprobe_booktection_qwen_mitishift_top3.yaml veilprobe
```

## Main MitiShift artifacts

```text
classifier/metrics.json                    Baseline AUC and TPR@FPR
classifier/predictions.jsonl               Baseline scores
features/features.jsonl                    Baseline membership features
mitishift/calibration/manifest.json        Calibration texts and probing views
mitishift/calibration/scores/*.jsonl       Original and selected-view calibration scores
mitishift/fpp_by_view.json                 FPP statistics for selected views
mitishift/selected_views.json              Selected Top-3 probing views
mitishift/shift_sample_matrix.npz          Score-weighted shift matrix S
mitishift/shift_matrix_meta.json           Metadata for S
mitishift/P_final.npz                      Bounded linear correction matrix
mitishift/features_corrected.jsonl         Corrected membership features
mitishift/metrics_corrected.json           Corrected AUC and TPR@FPR
mitishift/classifier/predictions.jsonl     Corrected prediction scores
```

See `docs/CHANGELOG_PAPER_ALIGNMENT.md` for a concise summary of the paper-alignment changes.

## Reproducing table summaries

Paper configs are grouped under `configs/paper/{veilprobe,dpdllm}`. The table script runs all configs in a directory and collects baseline/corrected metrics.

```bash
bash scripts/reproduce_table_main.sh configs/paper/veilprobe
DETECTOR=dpdllm bash scripts/reproduce_table_main.sh configs/paper/dpdllm
```

For fully fresh paper runs that regenerate probing views, perform the modular view-selection steps above before launching the final correction configs. To reproduce from the committed Top-3 views, run the paper configs directly.

The controlled Qwen base-vs-instruct comparison is kept separate from the 24 post-trained main settings:

```bash
bash scripts/reproduce_base_vs_instruct.sh
```
