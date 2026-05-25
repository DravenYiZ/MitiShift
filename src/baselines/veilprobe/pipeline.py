from __future__ import annotations

from typing import Any, Dict

from llm_audit.steps.step1_veilprobe import run_step1


def run(config: Dict[str, Any], force: bool = False):
    """Run VeilProbe with optional MitiShift correction from a loaded config."""
    return run_step1(config, force=force)
