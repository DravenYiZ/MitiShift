#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_audit.steps.step1_dpdllm import run_step1_dpdllm
from llm_audit.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DPDLLM baseline with optional MitiShift correction.")
    parser.add_argument("--config", required=True, type=Path, help="Path to a YAML config.")
    parser.add_argument("--force", action="store_true", help="Rebuild cached artifacts for this run.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cuda_visible = str((cfg.get("run", {}) or {}).get("cuda_visible_devices", "") or "").strip()
    if cuda_visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible

    metrics = run_step1_dpdllm(cfg, force=bool(args.force))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
