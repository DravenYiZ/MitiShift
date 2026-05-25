from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple


def prepare_dataset(cfg: Dict[str, Any], *, force: bool = False) -> None:
    """Verify local dataset files for the detector pipelines.

    Paper-aligned dataset generation is handled by
    `scripts/data_prep/prepare_paper_dataset.py`. This function only checks that
    the configured local JSONL files exist and never deletes local datasets.
    """
    ds = cfg.get("dataset", {}) or {}
    name = ds.get("name")
    storage_dir = Path(ds.get("storage_dir", "data/datasets/unknown"))
    storage_dir.mkdir(parents=True, exist_ok=True)

    members_path = storage_dir / "members.jsonl"
    nonmembers_path = storage_dir / "nonmembers.jsonl"

    source = ds.get("source", "local_only")
    if source == "local_only":
        if members_path.exists() and nonmembers_path.exists():
            return
        raise FileNotFoundError(
            f"dataset.source=local_only but files are missing in {storage_dir}. "
            f"Expected {members_path} and {nonmembers_path}."
        )

    raise NotImplementedError(
        f"Unknown dataset name: {name}. Paper runs expect local members.jsonl/nonmembers.jsonl files; "
        "use scripts/data_prep/prepare_paper_dataset.py for the four paper benchmarks."
    )


def load_dataset(storage_dir: Path) -> Tuple[Path, Path]:
    mp = storage_dir / "members.jsonl"
    np_ = storage_dir / "nonmembers.jsonl"
    if not mp.exists() or not np_.exists():
        raise FileNotFoundError(f"Missing dataset files in {storage_dir}.")
    return mp, np_
