from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import Dataset

from llm_audit.utils.jsonl import read_jsonl


def pairs_to_hf_dataset(
    pairs_jsonl: Path,
    *,
    src_field: str,
    tgt_field: str = "suffixes",
    max_suffixes: Optional[int] = None,
) -> Dataset:
    """Convert VeilProbe pairs JSONL to a HF Dataset for seq2seq mapper training.

    Each source example may have multiple target suffixes; we flatten them to (src, tgt) rows.

    Compatibility:
    - Older code called: pairs_to_hf_dataset(pairs_jsonl, src_field="text", max_suffixes=...)
    - Newer code calls: pairs_to_hf_dataset(pairs_jsonl, src_field="text", tgt_field="suffixes")
    """
    rows: List[Dict[str, Any]] = []

    for r in read_jsonl(pairs_jsonl):
        if src_field not in r:
            raise KeyError(f"Missing {src_field} in {pairs_jsonl}")

        src = str(r.get(src_field))

        tgt_val = r.get(tgt_field, [])
        if isinstance(tgt_val, list):
            suffixes = tgt_val
        else:
            suffixes = [tgt_val]

        if max_suffixes is not None:
            suffixes = suffixes[: int(max_suffixes)]

        for sfx in suffixes:
            rows.append(
                {
                    "id": str(r.get("id")),
                    "src": src,
                    "tgt": str(sfx),
                    "label": r.get("label"),
                }
            )

    return Dataset.from_list(rows)
