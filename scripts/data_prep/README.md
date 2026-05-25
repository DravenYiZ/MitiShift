# Data Preparation Scripts

This directory intentionally contains a single paper-aligned dataset builder.
It converts the four benchmarks used in the paper into the local
`members.jsonl` / `nonmembers.jsonl` format expected by the baseline and
MitiShift pipelines.

```bash
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_booktection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_arxivtection_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_bookmia_128_1000.yaml
python scripts/data_prep/prepare_paper_dataset.py --config configs/paper/dataset/prepare_wikimia_64.yaml
```

The builder uses benchmark-provided membership labels. It does not create
Qwen-specific temporal proxy splits or generated `runs/` artifacts.
