from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def _hf_map_value_to_device(v: Any) -> torch.device:
    """
    hf_device_map values can be: int, 'cuda:0', 'cpu', 'disk', torch.device, etc.
    """
    if isinstance(v, torch.device):
        return v
    if isinstance(v, int):
        return torch.device(f"cuda:{v}")
    if isinstance(v, str):
        s = v.strip().lower()
        if s.startswith("cuda"):
            return torch.device(v)
        if s == "cpu":
            return torch.device("cpu")
        # 'disk' or unknown -> treat as cpu for input placement
        return torch.device("cpu")
    return torch.device("cpu")


def model_uses_device_map(model: Any) -> bool:
    """
    True if model is dispatched by accelerate/transformers using hf_device_map.
    """
    hf_map = getattr(model, "hf_device_map", None)
    return isinstance(hf_map, dict) and len(hf_map) > 0


def infer_input_device(model: Any, fallback: Optional[torch.device] = None) -> torch.device:
    """
    Infer the most correct device for *inputs*:

    Priority:
    1) input embedding weight device (non-meta) if available
    2) hf_device_map (prefer embedding-like keys)
    3) model.device if available and non-meta
    4) fallback (cuda if available, else cpu)
    """
    if fallback is None:
        fallback = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Prefer get_input_embeddings().weight.device
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            dev = emb.weight.device
            if isinstance(dev, torch.device) and dev.type != "meta":
                return dev
    except Exception:
        pass

    # 2) Use hf_device_map if present (prefer embedding-like keys)
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict) and hf_map:
        # Prefer embed/token embedding module locations
        for k, v in hf_map.items():
            lk = str(k).lower()
            if "embed" in lk and ("token" in lk or "embed_tokens" in lk):
                return _hf_map_value_to_device(v)

        # Else pick first CUDA-like device if any
        for v in hf_map.values():
            dv = _hf_map_value_to_device(v)
            if dv.type != "cpu":
                return dv

        return torch.device("cpu")

    # 3) model.device
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type != "meta":
        return dev

    return fallback


def tensor_dict(batch_like: Any) -> Dict[str, torch.Tensor]:
    """
    Extract tensor fields from BatchEncoding/dict-like objects.
    """
    d = dict(batch_like)
    return {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}


def prepare_inputs_for_hf_model(
    batch_like: Any,
    model: Any,
    fallback: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:

    tens = tensor_dict(batch_like)

    dev = infer_input_device(model, fallback=fallback)

    if dev.type == "cpu":
        return {k: v.cpu() for k, v in tens.items()}

    return {k: v.to(dev) for k, v in tens.items()}
