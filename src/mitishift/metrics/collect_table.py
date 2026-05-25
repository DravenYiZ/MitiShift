from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_runs(runs_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        baseline_path = run_dir / "classifier" / "metrics.json"
        corrected_path = run_dir / "mitishift" / "metrics_corrected.json"
        if not baseline_path.exists():
            continue
        row: Dict[str, Any] = {"run": run_dir.name, "run_dir": str(run_dir), "baseline": read_json(baseline_path)}
        if corrected_path.exists():
            row["mitishift"] = read_json(corrected_path)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect baseline and MitiShift metrics from run directories.")
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    out = {"runs_root": str(args.runs_root), "runs": collect_runs(args.runs_root)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(str(args.output))


if __name__ == "__main__":
    main()
