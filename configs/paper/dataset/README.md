# Paper Dataset Configs

These four configs are the only dataset-generation configs kept for the paper
release. Each one is consumed by:

```bash
python scripts/data_prep/prepare_paper_dataset.py --config <config>
```

They write the local `members.jsonl` and `nonmembers.jsonl` files expected by
the paper run configs:

```text
prepare_booktection_128_1000.yaml  -> data/booktection_paper_128_1000
prepare_arxivtection_128_1000.yaml -> data/arxivtection_128_1000
prepare_bookmia_128_1000.yaml      -> data/bookmia_128_1000
prepare_wikimia_64.yaml            -> data/wikimia_64
```

The configs use benchmark-provided labels and do not define Qwen-specific
temporal proxy splits.
