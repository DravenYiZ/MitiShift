from __future__ import annotations

from typing import Any, Dict

from llm_audit.steps.step1_dpdllm import run_step1_dpdllm


def run(config: Dict[str, Any], force: bool = False):
    """Run DPDLLM with optional MitiShift correction from a loaded config."""
    return run_step1_dpdllm(config, force=force)
