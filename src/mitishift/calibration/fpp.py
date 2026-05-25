from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def load_score_map(path: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for row in read_jsonl(path):
        if "id" not in row or "score" not in row:
            continue
        scores[str(row["id"])] = float(row["score"])
    if not scores:
        raise ValueError(f"No usable id/score rows found in {path}")
    return scores


def load_ids(path: Optional[Path]) -> Optional[List[str]]:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("{") or text.startswith("["):
        obj = json.loads(text)
        if isinstance(obj, dict):
            values = obj.get("ids", obj.get("known_nontraining_ids", []))
            return [str(x) for x in values]
        if isinstance(obj, list):
            return [str(x) for x in obj]
    return [line.strip() for line in text.splitlines() if line.strip()]


def false_positive_pressure(
    baseline_scores: Mapping[str, float],
    view_scores: Mapping[str, float],
    ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    aligned_ids = list(ids) if ids is not None else sorted(set(baseline_scores) & set(view_scores))
    shifts: List[float] = []
    used_ids: List[str] = []
    for sample_id in aligned_ids:
        if sample_id not in baseline_scores or sample_id not in view_scores:
            continue
        shift = float(view_scores[sample_id]) - float(baseline_scores[sample_id])
        shifts.append(shift)
        used_ids.append(str(sample_id))

    arr = np.asarray(shifts, dtype=np.float64)
    pos = np.maximum(0.0, arr)
    return {
        "n": int(arr.size),
        "fpp": float(np.mean(pos)) if arr.size else 0.0,
        "mean_shift": float(np.mean(arr)) if arr.size else 0.0,
        "positive_shift_fraction": float(np.mean(arr > 0.0)) if arr.size else 0.0,
        "q95_shift": float(np.quantile(arr, 0.95)) if arr.size else 0.0,
        "ids_used": used_ids,
    }


def discover_view_score_files(view_score_dir: Path) -> Dict[str, Path]:
    files: Dict[str, Path] = {}
    for path in sorted(view_score_dir.glob("*.jsonl")):
        if path.stem in {"original", "baseline"}:
            continue
        files[path.stem] = path
    if not files:
        raise FileNotFoundError(f"No *.jsonl score files found in {view_score_dir}")
    return files


def parse_view_score_args(values: Sequence[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for value in values:
        if ":" not in value:
            raise ValueError(f"--view-score must use name:path format, got {value}")
        name, path = value.split(":", 1)
        out[name] = Path(path)
    return out


def compute_fpp_table(
    baseline_scores_path: Path,
    view_score_files: Mapping[str, Path],
    known_nontraining_ids_path: Optional[Path] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    baseline = load_score_map(baseline_scores_path)
    ids = load_ids(known_nontraining_ids_path)
    rows: List[Dict[str, Any]] = []
    for view_name, score_path in view_score_files.items():
        stats = false_positive_pressure(baseline, load_score_map(score_path), ids=ids)
        stats = {k: v for k, v in stats.items() if k != "ids_used"}
        rows.append({"view": str(view_name), "score_file": str(score_path), **stats})
    rows.sort(key=lambda row: (float(row["fpp"]), float(row["q95_shift"])), reverse=True)
    return {
        "definition": "FPP = mean max(0, q_view - q_original) on known non-training texts.",
        "baseline_scores": str(baseline_scores_path),
        "known_nontraining_ids": str(known_nontraining_ids_path) if known_nontraining_ids_path else None,
        "views": rows,
        "top_views": rows[: int(top_k)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute false-positive pressure and select Top-K probing views.")
    parser.add_argument("--baseline-scores", required=True, type=Path, help="JSONL with id, score for original-format samples.")
    parser.add_argument("--view-score-dir", type=Path, default=None, help="Directory containing one JSONL score file per view.")
    parser.add_argument("--view-score", action="append", default=[], help="View score file in name:path format. Can be repeated.")
    parser.add_argument("--known-nontraining-ids", type=Path, default=None, help="JSON/list/text file of known non-training IDs.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    view_files: Dict[str, Path] = {}
    if args.view_score_dir is not None:
        view_files.update(discover_view_score_files(args.view_score_dir))
    view_files.update(parse_view_score_args(args.view_score))
    if not view_files:
        raise ValueError("Provide --view-score-dir or at least one --view-score name:path entry.")

    output = compute_fpp_table(
        baseline_scores_path=args.baseline_scores,
        view_score_files=view_files,
        known_nontraining_ids_path=args.known_nontraining_ids,
        top_k=int(args.top_k),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "top_views": [v["view"] for v in output["top_views"]]}, indent=2))


if __name__ == "__main__":
    main()
