from __future__ import annotations

from typing import Any, Dict, List

from .hf_client import HFCausalClient
from .openai_chat import OpenAIChatClient


def make_target_client(cfg: Dict[str, Any]):
    t = cfg.get("target_llm", {}) or {}
    provider = t.get("provider", "hf_causal")
    run = cfg.get("run", {}) or {}
    device = str(run.get("device", "cuda"))
    cache_dir = run.get("cache_dir")

    if provider == "hf_causal":
        hf = t.get("hf", {}) or {}

        # target uses a single model_name (string)
        model_name = hf.get("model_name", None)
        if not model_name:
            # backward-compat: accept models: [..] and take first
            models = hf.get("models", None)
            if isinstance(models, list) and models:
                model_name = models[0]

        return HFCausalClient(
            model_name=str(model_name),
            device=device,
            dtype=str(hf.get("dtype", "float16")),
            cache_dir=cache_dir,
            max_context=int(hf.get("max_context", 2048)),
            device_map=hf.get("device_map", "auto"),
            offload_dir=hf.get("offload_dir"),
            max_memory=hf.get("max_memory"),
            trust_remote_code=bool(hf.get("trust_remote_code", False)),
            use_fast_tokenizer=bool(hf.get("use_fast_tokenizer", True)),
            enforce_no_cpu_offload=bool(hf.get("enforce_no_cpu_offload", False)),
            min_cuda_devices=int(hf.get("min_cuda_devices", 1) or 1),
        )

    if provider == "openai_chat":
        o = t.get("openai", {}) or {}
        return OpenAIChatClient(
            model=str(o.get("model", "gpt-4o-mini")),
            api_key=o.get("api_key"),
            base_url=o.get("base_url"),
        )

    raise ValueError(f"Unknown target_llm.provider: {provider}")


def make_proxy_clients(cfg: Dict[str, Any]) -> List[HFCausalClient]:
    """Create proxy LMs.

    Goal: allow distributing proxies across multiple GPUs with minimal config.

    Supported config keys (preferred):
      proxy_lm.hf.devices: ["cuda:0", "cuda:1", ...]

    Backward-compat:
      perturbation.proxy_device or run.device

    Notes:
    - For proxy models, we strongly prefer *no* accelerate sharding (device_map=None)
      because these models are small; sharding adds overhead and can slow OT a lot.
    """
    run = cfg.get("run", {}) or {}
    cache_dir = run.get("cache_dir")

    pert = cfg.get("perturbation", {}) or {}

    p = cfg.get("proxy_lm", {}) or {}
    provider = p.get("provider", "hf_causal")
    if provider != "hf_causal":
        raise ValueError(f"Unknown proxy_lm.provider: {provider}")

    hf = p.get("hf", {}) or {}
    models = hf.get("models", ["distilgpt2"])
    dtype = str(hf.get("dtype", "float16"))

    # Device assignment (round-robin) across proxies.
    devices = hf.get("devices", None) or pert.get("proxy_devices", None)

    if devices is None:
        # Backward compatible single device
        single = str(pert.get("proxy_device", run.get("device", "cpu")))
        devices = [single] * len(models)
    else:
        if isinstance(devices, str):
            devices = [devices] * len(models)
        elif isinstance(devices, list):
            if len(devices) < len(models):
                devices = [str(devices[i % len(devices)]) for i in range(len(models))]
            else:
                devices = [str(d) for d in devices[: len(models)]]
        else:
            raise TypeError("proxy_lm.hf.devices (or perturbation.proxy_devices) must be a string or a list[str]")

    clients: List[HFCausalClient] = []
    for m, dev in zip(models, devices):
        clients.append(
            HFCausalClient(
                model_name=str(m),
                device=str(dev),
                dtype=dtype,
                cache_dir=cache_dir,
                max_context=int(hf.get("max_context", 1024)),
                # Force *no* sharding for proxies unless user explicitly sets it.
                device_map=hf.get("device_map", None),
                offload_dir=hf.get("offload_dir"),
                max_memory=hf.get("max_memory"),
                trust_remote_code=bool(hf.get("trust_remote_code", False)),
                use_fast_tokenizer=bool(hf.get("use_fast_tokenizer", True)),
                enforce_no_cpu_offload=bool(hf.get("enforce_no_cpu_offload", False)),
                min_cuda_devices=int(hf.get("min_cuda_devices", 1) or 1),
            )
        )

    return clients


# Aliases used across the repo
create_target_client = make_target_client
create_proxy_clients = make_proxy_clients
