from __future__ import annotations

import inspect
from dataclasses import is_dataclass
from typing import Any, Dict, Type, TypeVar

T = TypeVar("T")


def dataclass_from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
    """Safely construct a dataclass instance from a config dict.

    This repo has multiple config formats across iterations. A strict
    `Cls(**cfg)` often fails with `unexpected keyword` when users run
    older YAMLs or copy sections between steps.

    Behavior:
    - Filters unknown keys based on `__init__` signature.
    - Passes through known keys only.
    - Raises if `cls` is not a dataclass.
    """
    if not is_dataclass(cls):
        raise TypeError(f"dataclass_from_dict expects a dataclass type, got: {cls}")

    src = dict(data or {})
    sig = inspect.signature(cls)  # dataclass __init__
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in src.items() if k in allowed}
    return cls(**filtered)  # type: ignore[arg-type]
