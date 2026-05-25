#!/usr/bin/env python
"""Write the 10 dataset-aware candidate probing views into a run config.

Use this before the FPP-ranking step. The output config sets
mitishift_correction.calibration_only=true so the run produces calibration
features/scores and FPP files without applying the final correction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_views(obj: Dict[str, Any]) -> List[Dict[str, str]]:
    raw = obj.get("candidate_views", obj.get("selected_views", obj.get("views", [])))
    out: List[Dict[str, str]] = []
    for row in raw:
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        out.append({"name": name, "prefix": str(row.get("prefix", ""))})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Insert candidate probing views into a MitiShift YAML config.")
    parser.add_argument("--config", required=True, type=Path, help="Input YAML config.")
    parser.add_argument("--candidate-views", required=True, type=Path, help="JSON from select_candidate_views.sh.")
    parser.add_argument("--output", required=True, type=Path, help="Output YAML config with candidate views.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    candidates = load_json(args.candidate_views)
    views = extract_views(candidates)
    if len(views) == 0:
        raise ValueError(f"No candidate views found in {args.candidate_views}")

    block = dict(cfg.get("mitishift_correction") or cfg.get("mitishift") or {})
    block["enabled"] = True
    block["calibration_only"] = True
    block["views"] = views
    block["candidate_view_count"] = len(views)
    block["candidate_views_from"] = str(args.candidate_views)
    cfg["mitishift_correction"] = block
    cfg.pop("mitishift", None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "candidate_views": [v["name"] for v in views]}, indent=2))


if __name__ == "__main__":
    main()
