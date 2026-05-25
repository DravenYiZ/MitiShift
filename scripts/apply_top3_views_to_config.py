#!/usr/bin/env python
"""Write FPP-selected Top-3 probing views into a run config.

This script implements the third modular step used in the paper workflow:
(1) choose 10 candidate views, (2) compute FPP and select Top-3, and
(3) write those Top-3 views into the MitiShift correction config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Insert FPP-selected Top-3 views into a MitiShift YAML config.")
    parser.add_argument("--config", required=True, type=Path, help="Input YAML config.")
    parser.add_argument("--candidate-views", required=True, type=Path, help="JSON from select_candidate_views.sh.")
    parser.add_argument("--fpp-top3", required=True, type=Path, help="JSON from select_top3_views.sh.")
    parser.add_argument("--output", required=True, type=Path, help="Output YAML config with selected views.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    candidates = load_json(args.candidate_views)
    fpp = load_json(args.fpp_top3)

    cand_items: List[Dict[str, Any]] = list(candidates.get("candidate_views", candidates.get("selected_views", candidates.get("views", []))))
    by_name = {str(v.get("name")): v for v in cand_items}
    selected: List[Dict[str, str]] = []
    missing: List[str] = []
    for row in fpp.get("top_views", [])[:3]:
        name = str(row.get("view", row.get("name", "")))
        if name not in by_name:
            missing.append(name)
            continue
        v = by_name[name]
        selected.append({"name": name, "prefix": str(v.get("prefix", ""))})

    if missing:
        raise ValueError(f"Top-3 view names are missing from candidate view file: {missing}")
    if len(selected) != 3:
        raise ValueError(f"Expected 3 selected views, got {len(selected)}")

    block = dict(cfg.get("mitishift_correction") or cfg.get("mitishift") or {})
    block["enabled"] = True
    block["calibration_only"] = False
    block["views"] = selected
    block["selected_view_count"] = 3
    block["selected_views_from"] = str(args.fpp_top3)
    block["candidate_views_from"] = str(args.candidate_views)
    cfg["mitishift_correction"] = block
    cfg.pop("mitishift", None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "selected_views": [v["name"] for v in selected]}, indent=2))


if __name__ == "__main__":
    main()
