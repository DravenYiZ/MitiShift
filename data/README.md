# Data

Place benchmark data under the `dataset.storage_dir` used by the run config:

```text
data/booktection_paper_128_1000/members.jsonl
data/booktection_paper_128_1000/nonmembers.jsonl
```

Each JSONL row should contain:

```json
{"id": "sample_id", "text": "text to audit", "label": 1}
```

Use `label: 1` for member texts and `label: 0` for known non-training texts.

The paper experiments use WikiMIA, BookMIA, BookTection, and ArxivTection.
Prepare them with `scripts/data_prep/prepare_paper_dataset.py` and the configs
under `configs/paper/dataset/`. Raw datasets and large generated outputs are not
committed to the repository.
