from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml


class DupCheckLoader(yaml.SafeLoader):
    """YAML loader that errors on duplicate keys to avoid silently-wrong configs."""
    pass


def _construct_mapping_no_dups(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            line = getattr(key_node.start_mark, 'line', -1) + 1
            raise ValueError(f"Duplicate YAML key: {key!r} at line {line}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


DupCheckLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_dups,
)


def _is_mapping(x: Any) -> bool:
    return isinstance(x, Mapping)


def _as_dict(x: Any) -> Dict[str, Any]:
    if _is_mapping(x):
        return dict(x)
    return {}


def _merge_missing_top_level(cfg: Dict[str, Any], nested: Dict[str, Any], key: str) -> None:
    """
    If cfg[key] is missing/empty, promote nested[key] to top level.
    Top-level values take precedence when present.
    """
    top_val = cfg.get(key, None)
    if top_val is None or top_val == {}:
        nested_val = nested.get(key, None)
        if _is_mapping(nested_val):
            cfg[key] = deepcopy(dict(nested_val))


def _normalize_provider(section: Dict[str, Any]) -> None:
    """
    Normalize provider/backend aliases for a single LLM config section.
    """
    provider = str(section.get("provider", "") or "").strip().lower()
    backend = str(section.get("backend", "") or "").strip().lower()

    # backend -> provider if provider missing
    if not provider and backend:
        if backend in {"hf", "huggingface", "transformers", "hf_causal"}:
            section["provider"] = "hf_causal"
        elif backend in {"openai", "openai_chat"}:
            section["provider"] = "openai_chat"
        return

    # provider alias cleanup (some people mistakenly write provider: hf)
    if provider in {"hf", "huggingface", "transformers"}:
        section["provider"] = "hf_causal"
    elif provider in {"openai", "openai_chat"}:
        section["provider"] = "openai_chat"


def _canonicalize_target_llm(cfg: Dict[str, Any]) -> None:
    t = cfg.get("target_llm")
    if not _is_mapping(t):
        return
    t = cfg["target_llm"] = dict(t)
    _normalize_provider(t)


def _canonicalize_proxy_lm_key(cfg: Dict[str, Any]) -> None:
    """
    Unify proxy keys:
      - proxy_lm (expected by this repo)
      - proxy_llm / proxy_llms (common in other implementations)
    """
    if "proxy_lm" in cfg and _is_mapping(cfg["proxy_lm"]):
        return

    # Try alternatives in priority order
    for alt in ("proxy_lm", "proxy_llms", "proxy_llm"):
        if alt in cfg:
            val = cfg.pop(alt)

            # dict -> directly use as proxy_lm
            if _is_mapping(val):
                cfg["proxy_lm"] = dict(val)
                return

            # list of model names -> wrap
            if isinstance(val, list):
                cfg["proxy_lm"] = {
                    "provider": "hf_causal",
                    "hf": {"models": [str(x) for x in val]},
                }
                return

            # single string -> wrap
            if isinstance(val, str):
                cfg["proxy_lm"] = {
                    "provider": "hf_causal",
                    "hf": {"models": [val]},
                }
                return


def _canonicalize_proxy_lm_fields(cfg: Dict[str, Any]) -> None:
    """
    Normalize proxy_lm section:
      - provider/backend aliases
      - hf.model_name -> hf.models
    """
    p = cfg.get("proxy_lm")
    if not _is_mapping(p):
        return
    p = cfg["proxy_lm"] = dict(p)

    _normalize_provider(p)

    hf = p.get("hf")
    if not _is_mapping(hf):
        return
    hf = p["hf"] = dict(hf)

    # model_name -> models
    if "models" not in hf:
        if "model_name" in hf and hf["model_name"]:
            hf["models"] = [str(hf["model_name"])]
        elif "model" in hf and hf["model"]:
            hf["models"] = [str(hf["model"])]

    # If still not set, fallback
    if "models" not in hf or not hf["models"]:
        hf["models"] = ["distilgpt2"]


def canonicalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize config structure so pipeline code can read expected top-level keys.

    Supports configs that nest Step1 sections under `veilprobe:` by promoting them
    to top-level when missing.
    Also normalizes target_llm and proxy_lm/proxy_llms/provider/backend aliases.
    """
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a mapping.")

    # Promote veilprobe.* sections to top-level when absent.
    vp = cfg.get("veilprobe")
    if _is_mapping(vp):
        vp = dict(vp)
        for k in ("sampling", "perturbation", "mapper", "features", "classifier", "ground_truth"):
            _merge_missing_top_level(cfg, vp, k)

    # Normalize target_llm
    _canonicalize_target_llm(cfg)

    # Normalize proxy LMs
    _canonicalize_proxy_lm_key(cfg)
    _canonicalize_proxy_lm_fields(cfg)

    return cfg


def load_config(path: Path) -> Dict[str, Any]:
    """Load YAML config and canonicalize its structure."""
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=DupCheckLoader)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a mapping.")
    return canonicalize_config(cfg)


def dump_config(path: Path, cfg: Dict[str, Any]) -> None:
    """Write config dict to YAML for reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
