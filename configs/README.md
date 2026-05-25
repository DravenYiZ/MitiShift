# Configs

`configs/examples/` contains compact templates for quick baseline and MitiShift runs.

`configs/paper/` contains paper-run templates grouped by detector and dataset preparation. These configs use relative paths and should be checked against the local dataset/model setup before launching large jobs.

`configs/paper/dataset/` contains only the four paper dataset-preparation configs consumed by `scripts/data_prep/prepare_paper_dataset.py`.

`configs/paper/base_vs_instruct/` contains the controlled Qwen2.5-7B base vs Qwen2.5-7B-Instruct BookTection comparison from the paper. It is separate from the main VeilProbe/DPDLLM config folders so the 24 post-trained main settings remain unchanged.
