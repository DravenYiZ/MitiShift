from __future__ import annotations

import hashlib
import inspect
import re
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_audit.llm_clients.base import BaseLLMClient, GenerationConfig
from llm_audit.utils.hf_device import model_uses_device_map, prepare_inputs_for_hf_model

# --- transformers KV-cache compatibility (v4.46 -> v5.x) ---
def _try_import_cache_classes():
    """Best-effort import of Cache/DynamicCache across transformers versions."""
    try:
        from transformers.cache_utils import Cache, DynamicCache  # type: ignore
        return Cache, DynamicCache
    except Exception:
        try:
            from transformers import Cache, DynamicCache  # type: ignore
            return Cache, DynamicCache
        except Exception:
            return None, None


def _new_dynamic_cache(model: Any):
    """Create an empty DynamicCache instance if available, else None."""
    Cache, DynamicCache = _try_import_cache_classes()
    if DynamicCache is None:
        return None
    # Signature has changed across versions; try the common forms.
    try:
        return DynamicCache()
    except TypeError:
        try:
            return DynamicCache(config=getattr(model, 'config', None))
        except TypeError:
            try:
                return DynamicCache(getattr(model, 'config', None))
            except Exception:
                return None


def _ensure_cache_format(model: Any, past: Any):
    """Ensure `past_key_values` is a Cache instance when possible.

    - If `past` is already a Cache, return as-is.
    - If `past` is legacy tuple-of-tuples and DynamicCache supports conversion, convert it.
    - Otherwise return `past` unchanged.
    """
    Cache, DynamicCache = _try_import_cache_classes()
    if Cache is not None and isinstance(past, Cache):
        return past
    if DynamicCache is None:
        return past
    if isinstance(past, tuple):
        # Best-effort legacy -> Cache conversion across versions.
        try:
            return DynamicCache.from_legacy_cache(past)
        except TypeError:
            # Some builds require num_hidden_layers.
            try:
                n = int(getattr(getattr(model, 'config', None), 'num_hidden_layers'))
                return DynamicCache.from_legacy_cache(past, num_hidden_layers=n)
            except Exception:
                return past
        except Exception:
            return past
    return past
# --- end KV-cache compatibility ---



def _get_torch_dtype(dtype: Optional[str]) -> Optional[torch.dtype]:
    if not dtype:
        return None
    d = str(dtype).lower().strip()
    if d in {"float16", "fp16", "half"}:
        return torch.float16
    if d in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if d in {"float32", "fp32"}:
        return torch.float32
    return None


def _normalize_max_memory(max_memory: Any) -> Optional[Dict[Any, str]]:
    """Normalize user config into transformers 'max_memory' format.

    transformers/accelerate accept keys:
      - int CUDA device indices (0, 1, ...)
      - "cpu"
      - optionally "disk"

    We also accept user-friendly keys like "cuda:0", "cuda0", "gpu:1", etc.
    """
    if not max_memory or not isinstance(max_memory, dict):
        return None

    out: Dict[Any, str] = {}
    for k, v in max_memory.items():
        key: Any = k
        if isinstance(k, str):
            ks = k.strip().lower().replace(" ", "")
            if ks in {"cpu", "disk"}:
                key = ks
            elif ks.isdigit():
                key = int(ks)
            else:
                m = re.match(r"^(cuda|gpu)[:]?([0-9]+)$", ks)
                if m:
                    key = int(m.group(2))
                elif ks in {"cuda", "gpu"}:
                    key = 0
        out[key] = str(v)
    return out


def _common_from_pretrained_kwargs(
    *,
    device_map: Any,
    cache_dir: Optional[str],
    offload_dir: Optional[str],
    max_memory: Any,
    trust_remote_code: bool,
) -> Dict[str, Any]:
    """Args that are stable across transformers versions."""
    kwargs: Dict[str, Any] = {
        "cache_dir": cache_dir,
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
    }

    if device_map is not None:
        kwargs["device_map"] = device_map

    if offload_dir:
        kwargs["offload_folder"] = offload_dir

    mm = _normalize_max_memory(max_memory)
    if mm:
        kwargs["max_memory"] = mm

    # Speed: prefer SDPA if supported by this transformers build.
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    if "attn_implementation" in sig.parameters:
        kwargs.setdefault("attn_implementation", "sdpa")

    return kwargs


def _validate_device_map(
    *,
    model_name: str,
    hf_device_map: Any,
    enforce_no_cpu_offload: bool,
    min_cuda_devices: int,
) -> None:
    """Fail-fast checks to prevent silent CPU/disk offload."""
    if not isinstance(hf_device_map, dict) or not hf_device_map:
        return

    devices = list(hf_device_map.values())

    def _is_cpu_or_disk(v: Any) -> bool:
        if v is None:
            return False
        if isinstance(v, str):
            vs = v.lower()
            return vs.startswith("cpu") or vs.startswith("disk")
        return False

    if enforce_no_cpu_offload:
        bad = sorted({str(v) for v in devices if _is_cpu_or_disk(v)})
        if bad:
            raise RuntimeError(
                f"[HFCausalClient] Model '{model_name}' was partially offloaded to CPU/disk via device_map, "
                f"which is extremely slow for sampling. Offloaded targets: {bad}.\n"
                f"Fix: increase target_llm.hf.max_memory for GPUs (cuda:0 + cuda:1) or enable quantization."
            )

    cuda_ids = set()
    for v in devices:
        if isinstance(v, int):
            cuda_ids.add(int(v))
        elif isinstance(v, str):
            m = re.match(r"^cuda:([0-9]+)$", v.lower().strip())
            if m:
                cuda_ids.add(int(m.group(1)))

    if min_cuda_devices and int(min_cuda_devices) > 1 and len(cuda_ids) < int(min_cuda_devices):
        raise RuntimeError(
            f"[HFCausalClient] Model '{model_name}' is not using enough GPUs under device_map "
            f"(found {len(cuda_ids)} CUDA device(s), require >= {int(min_cuda_devices)}).\n"
            f"Fix: set target_llm.hf.max_memory for multiple GPUs (cuda:0, cuda:1, ...) and keep device_map='auto'."
        )


class HFCausalClient(BaseLLMClient):
    """HuggingFace causal LM client.

    Key design points:
    - Decoder-only models MUST use left padding for correct batched generation.
    - If model is dispatched via accelerate (hf_device_map exists), inputs can be on CPU,
      but to avoid warnings/overhead we move inputs to the embedding device when it's CUDA.
    - Decode suffix by token slicing (never string prefix matching).
    - For speed, try batch generation (num_return_sequences=n) and fallback to sequential on OOM.
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        device_map: Any = "auto",
        offload_dir: Optional[str] = None,
        max_memory: Any = None,
        dtype: Optional[str] = None,
        max_context: int = 2048,
        trust_remote_code: bool = False,
        use_fast_tokenizer: bool = True,
        enforce_no_cpu_offload: bool = False,
        min_cuda_devices: int = 1,
    ) -> None:
        self.model_name = str(model_name)
        self.cache_dir = cache_dir
        self.device_str = str(device)
        self.device_map = device_map
        self.offload_dir = offload_dir
        self.max_memory = max_memory
        self.dtype_str = dtype
        self.max_context = int(max_context)
        self.trust_remote_code = bool(trust_remote_code)
        self.use_fast_tokenizer = bool(use_fast_tokenizer)
        self.enforce_no_cpu_offload = bool(enforce_no_cpu_offload)
        self.min_cuda_devices = int(min_cuda_devices) if min_cuda_devices is not None else 1

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            use_fast=self.use_fast_tokenizer,
            trust_remote_code=self.trust_remote_code,
        )

        # Decoder-only models: MUST left-pad for correct batched generation
        self.tokenizer.padding_side = "left"

        # Ensure pad token exists (Llama-family often lacks it)
        self._added_pad_token = False
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                # Rare fallback: add a pad token; we'll resize embeddings after model loads
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                self._added_pad_token = True

        torch_dtype = _get_torch_dtype(self.dtype_str)
        base_kwargs = _common_from_pretrained_kwargs(
            device_map=self.device_map,
            cache_dir=self.cache_dir,
            offload_dir=self.offload_dir,
            max_memory=self.max_memory,
            trust_remote_code=self.trust_remote_code,
        )

        # Robust dtype handling across transformers versions:
        # - Newer versions prefer `dtype=...`
        # - Older versions use `torch_dtype=...`
        if torch_dtype is None:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **base_kwargs)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch_dtype, **base_kwargs)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, torch_dtype=torch_dtype, **base_kwargs
                )

        # If we added a new pad token, resize embeddings now that model exists.
        if self._added_pad_token:
            try:
                self.model.resize_token_embeddings(len(self.tokenizer))
            except Exception:
                pass

        # Fail-fast to avoid silent CPU/disk offload (the main cause of low GPU util).
        if model_uses_device_map(self.model):
            _validate_device_map(
                model_name=self.model_name,
                hf_device_map=getattr(self.model, "hf_device_map", None),
                enforce_no_cpu_offload=self.enforce_no_cpu_offload,
                min_cuda_devices=self.min_cuda_devices,
            )
        else:
            # Not using accelerate dispatch: place model on requested device.
            try:
                dev = torch.device(self.device_str)
            except Exception:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(dev)

        self.model.eval()

    def _move_inputs_to_embedding_device(self, model_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """To avoid CPU->GPU overhead and transformers warnings, move inputs to the embedding device when possible."""
        try:
            emb_dev = self.model.get_input_embeddings().weight.device
            if isinstance(emb_dev, torch.device) and emb_dev.type == "cuda":
                for k in ("input_ids", "attention_mask"):
                    if k in model_inputs and isinstance(model_inputs[k], torch.Tensor):
                        if model_inputs[k].device.type != "cuda":
                            model_inputs[k] = model_inputs[k].to(emb_dev, non_blocking=True)
                        elif model_inputs[k].device != emb_dev:
                            model_inputs[k] = model_inputs[k].to(emb_dev, non_blocking=True)
        except Exception:
            pass
        return model_inputs

    @torch.no_grad()
    def generate(self, prompt: str, cfg: GenerationConfig) -> List[str]:
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context,
        )

        fallback = torch.device(self.device_str) if self.device_str else torch.device("cpu")
        model_inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=fallback)
        model_inputs = self._move_inputs_to_embedding_device(model_inputs)

        max_new = int(getattr(cfg, "max_new_tokens", 128) or 128)
        n = int(getattr(cfg, "n_suffixes", getattr(cfg, "n", 1)) or 1)

        temperature = getattr(cfg, "temperature", None)
        top_p = getattr(cfg, "top_p", None)
        do_sample = bool(temperature is not None and float(temperature) > 0)

        base_gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            base_gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                base_gen_kwargs["top_p"] = float(top_p)

        # input length for slicing suffix tokens
        attn = model_inputs.get("attention_mask", None)
        if attn is not None:
            input_len = int(attn[0].sum().item())
        else:
            input_len = int(model_inputs["input_ids"].shape[1])

        def _decode(out_ids: torch.Tensor) -> List[str]:
            res: List[str] = []
            for i in range(out_ids.shape[0]):
                gen_ids = out_ids[i, input_len:]
                res.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
            return res

        # Fast path: generate N suffixes in one call
        try:
            out_ids = self.model.generate(**model_inputs, num_return_sequences=n, **base_gen_kwargs)
            return _decode(out_ids)

        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg)
            if (not is_oom) or n <= 1:
                raise

            # OOM fallback: sequential generation (safe but slower)
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            results: List[str] = []
            for _ in range(n):
                out_ids = self.model.generate(**model_inputs, num_return_sequences=1, **base_gen_kwargs)
                results.extend(_decode(out_ids))
            return results

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], cfg: GenerationConfig, *, per_sample_seeds: Optional[List[int]] = None) -> List[List[str]]:
        """Generate suffixes for a batch of prompts.

        Returns: list of length B, each entry is a list of n suffix strings.
        """
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_context,
        )

        fallback = torch.device(self.device_str) if self.device_str else torch.device("cpu")
        model_inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=fallback)
        model_inputs = self._move_inputs_to_embedding_device(model_inputs)

        max_new = int(getattr(cfg, "max_new_tokens", 128) or 128)
        n = int(getattr(cfg, "n_suffixes", getattr(cfg, "n", 1)) or 1)

        temperature = getattr(cfg, "temperature", None)
        top_p = getattr(cfg, "top_p", None)
        do_sample = bool(temperature is not None and float(temperature) > 0)

        # Optional per-sample RNG streams (Paired RNG).
        # If provided, we pass a list of torch.Generator objects to transformers.generate()
        # so each prompt uses a deterministic RNG stream (keyed by sample id) while still
        # benefiting from batched inference.
        #
        # IMPORTANT (n_suffixes > 1):
        # transformers expands the batch internally when num_return_sequences>1, and the
        # mapping between per-sample generators and expanded rows is version-dependent.
        # To keep strict paired behavior, we explicitly expand inputs to (B*n) and set
        # num_return_sequences=1, deriving a deterministic seed for each (sample, suffix_idx).
        generators = None
        expanded = False
        B = len(prompts)

        # Some older / vendor-patched transformers builds do NOT accept `generator=...` in model.generate().
        # In that case, env_views will fall back to *per-sample* generation (extremely slow).
        # To keep Paired RNG *and* batching, we provide a compatibility implementation that
        # performs sampling ourselves while keeping the forward passes batched.
        supports_generator_kwarg = True
        try:
            sig = inspect.signature(self.model.generate)
            supports_generator_kwarg = "generator" in sig.parameters
        except Exception:
            supports_generator_kwarg = False

        def _derive_seed(seed: int, suffix_idx: int) -> int:
            msg = f"{int(seed)}|{int(suffix_idx)}".encode("utf-8")
            h = hashlib.sha256(msg).digest()
            return int.from_bytes(h[:8], "big") % (2**31 - 1)

        def _get_sampling_device() -> torch.device:
            dev = None
            try:
                out_emb = self.model.get_output_embeddings()
                if out_emb is not None and hasattr(out_emb, "weight"):
                    dev = out_emb.weight.device
            except Exception:
                dev = None
            if dev is None:
                try:
                    dev = next(self.model.parameters()).device
                except Exception:
                    dev = model_inputs["input_ids"].device
            if not isinstance(dev, torch.device):
                dev = torch.device(str(dev))
            return dev

        def _sample_next_tokens_top_p(
            logits: torch.Tensor,
            gens: List[torch.Generator],
            *,
            temperature: float,
            top_p: Optional[float],
            unfinished: Optional[torch.Tensor],
            pad_token_id: int,
        ) -> torch.Tensor:
            # Greedy
            if temperature <= 0:
                return torch.argmax(logits, dim=-1)

            l = logits.float() / float(temperature)

            # No nucleus filter
            if top_p is None or float(top_p) >= 1.0:
                probs = torch.softmax(l, dim=-1)
                out = torch.empty((probs.shape[0],), dtype=torch.long, device=probs.device)
                for i in range(probs.shape[0]):
                    if unfinished is not None and not bool(unfinished[i].item()):
                        out[i] = int(pad_token_id)
                    else:
                        out[i] = torch.multinomial(probs[i], 1, generator=gens[i]).squeeze(0)
                return out

            tp = float(top_p)
            # Exact top-p: sort full vocab (batch sizes here are small: batch_size*n_suffixes)
            sorted_logits, sorted_indices = torch.sort(l, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(sorted_probs, dim=-1)

            out = torch.empty((sorted_probs.shape[0],), dtype=torch.long, device=sorted_probs.device)
            V = int(sorted_probs.shape[1])
            for i in range(sorted_probs.shape[0]):
                if unfinished is not None and not bool(unfinished[i].item()):
                    out[i] = int(pad_token_id)
                    continue
                # smallest k reaching top_p; keep >=1
                k = int((cumprobs[i] <= tp).sum().item()) + 1
                if k < 1:
                    k = 1
                if k > V:
                    k = V
                p = sorted_probs[i, :k]
                ps = p.sum()
                if ps.item() <= 0:
                    out[i] = sorted_indices[i, 0]
                    continue
                p = p / ps
                j = torch.multinomial(p, 1, generator=gens[i]).squeeze(0)
                out[i] = sorted_indices[i, int(j)]
            return out

        def _generate_batch_manual_paired_rng(
            *,
            model_inputs: Dict[str, Any],
            gens: List[torch.Generator],
            max_new: int,
            n_total: int,
            temperature: float,
            top_p: Optional[float],
            pad_token_id: int,
            eos_token_id: Optional[int],
        ) -> List[str]:
            input_ids = model_inputs["input_ids"]
            attn = model_inputs.get("attention_mask", None)

            # Prefill (KV-cache compatibility):
            # Newer transformers prefer a Cache object (e.g., DynamicCache).
            # If we pass an empty Cache on the first forward, models will keep using the modern cache format
            # and we avoid the legacy tuple-of-tuples warning / future breakage in transformers v5.x.
            cache = _new_dynamic_cache(self.model)
            prefill_kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
            if attn is not None:
                prefill_kwargs["attention_mask"] = attn
            if cache is not None:
                try:
                    prefill_kwargs["past_key_values"] = cache
                    out0 = self.model(**prefill_kwargs)
                except TypeError:
                    # Some older / vendor-patched builds may not accept Cache objects here.
                    prefill_kwargs.pop("past_key_values", None)
                    cache = None
                    out0 = self.model(**prefill_kwargs)
            else:
                out0 = self.model(**prefill_kwargs)
            past = getattr(out0, "past_key_values", None)
            if past is None and cache is not None:
                # Some models mutate the cache in-place and may not return it explicitly.
                past = cache
            past = _ensure_cache_format(self.model, past)
            if past is None:
                # Fallback: extremely rare. If the model does not expose/return KV cache,
                # the manual batched sampler cannot proceed safely. Use slow per-sample generate() instead.
                outs: List[str] = []
                prompt_len = int(input_ids.shape[1])
                for ii in range(n_total):
                    seed = int(gens[ii].initial_seed())
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    row_inputs: Dict[str, Any] = {}
                    for k, v in model_inputs.items():
                        if torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == n_total:
                            row_inputs[k] = v[ii : ii + 1]
                        else:
                            row_inputs[k] = v
                    row_gen_kwargs: Dict[str, Any] = dict(
                        max_new_tokens=int(max_new),
                        do_sample=True,
                        temperature=float(temperature),
                        use_cache=True,
                        pad_token_id=int(pad_token_id),
                        eos_token_id=int(eos_token_id) if eos_token_id is not None else None,
                        num_return_sequences=1,
                    )
                    if top_p is not None:
                        row_gen_kwargs["top_p"] = float(top_p)
                    row_out = self.model.generate(**row_inputs, **row_gen_kwargs)
                    gen_ids = row_out[0, prompt_len:]
                    outs.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
                return outs
            logits = out0.logits[:, -1, :]

            if eos_token_id is not None:
                unfinished = torch.ones((n_total,), dtype=torch.bool, device=logits.device)
            else:
                unfinished = None

            gen_tokens = torch.empty((n_total, max_new), dtype=torch.long, device=logits.device)

            in_dev = input_ids.device
            if attn is not None:
                attn = attn.to(in_dev)

            for t in range(max_new):
                next_tok = _sample_next_tokens_top_p(
                    logits,
                    gens,
                    temperature=float(temperature),
                    top_p=top_p,
                    unfinished=unfinished,
                    pad_token_id=int(pad_token_id),
                )

                gen_tokens[:, t] = next_tok

                if unfinished is not None and eos_token_id is not None:
                    unfinished = unfinished & (next_tok != int(eos_token_id))
                    if not bool(unfinished.any().item()):
                        break

                nxt_in = next_tok.to(in_dev).unsqueeze(-1)
                if attn is not None:
                    ones = torch.ones((n_total, 1), dtype=attn.dtype, device=in_dev)
                    attn = torch.cat([attn, ones], dim=1)
                    out = self.model(input_ids=nxt_in, attention_mask=attn, past_key_values=past, use_cache=True)
                else:
                    out = self.model(input_ids=nxt_in, past_key_values=past, use_cache=True)
                new_past = getattr(out, "past_key_values", None)
                if new_past is not None:
                    past = new_past
                past = _ensure_cache_format(self.model, past)
                logits = out.logits[:, -1, :]

            # Decode
            outs: List[str] = []
            gen_cpu = gen_tokens.detach().to("cpu")
            for i in range(n_total):
                ids = gen_cpu[i].tolist()
                if eos_token_id is not None:
                    try:
                        cut = ids.index(int(eos_token_id))
                        ids = ids[:cut]
                    except ValueError:
                        pass
                outs.append(self.tokenizer.decode(ids, skip_special_tokens=True))
            return outs

        if per_sample_seeds is not None and do_sample:
            if len(per_sample_seeds) != B:
                raise ValueError(
                    f"[HFCausalClient.generate_batch] per_sample_seeds length mismatch: {len(per_sample_seeds)} != {B}"
                )

            # Expand inputs if we need multiple suffixes per prompt.
            if n > 1:
                expanded = True

                exp_seeds: List[int] = []
                for s in per_sample_seeds:
                    for j in range(n):
                        exp_seeds.append(_derive_seed(int(s), j))
                per_sample_seeds = exp_seeds

                # Repeat each tensor input along batch dimension.
                rep_inputs: Dict[str, Any] = {}
                for k, v in model_inputs.items():
                    if torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == B:
                        rep_inputs[k] = v.repeat_interleave(n, dim=0)
                    else:
                        rep_inputs[k] = v
                model_inputs = rep_inputs

            # IMPORTANT: the sampling op (multinomial) runs on the logits device, which for
            # sharded models (device_map) is typically the output embedding / lm_head device.
            # Generators must live on the SAME CUDA device as the sampling tensor, otherwise
            # torch will raise and we will fall back to slow per-sample generation.
            dev = _get_sampling_device()

            generators = []
            for s in per_sample_seeds:
                g = torch.Generator(device=dev)
                g.manual_seed(int(s))
                generators.append(g)

        num_return_sequences = 1 if expanded else n

        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            num_return_sequences=num_return_sequences,
        )
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)

        if generators is not None:
            # If transformers supports generator kwarg, use the fast native path.
            # Otherwise, use our compatibility batched sampler.
            if supports_generator_kwarg:
                gen_kwargs["generator"] = generators

        # IMPORTANT (bugfix):
        # With decoder-only + left padding, transformers.generate() returns:
        #   [PAD ... PAD | prompt_tokens ...] + generated_tokens
        # for every row, where the prompt part has a *fixed padded length* L across the batch.
        # Therefore, the generated suffix starts at position L, NOT at the per-example real length.
        prompt_len = int(model_inputs["input_ids"].shape[1])  # padded prompt length L

        # If generator kwarg is unsupported, keep batching and sample ourselves.
        if generators is not None and (not supports_generator_kwarg):
            flat = _generate_batch_manual_paired_rng(
                model_inputs=model_inputs,
                gens=generators,
                max_new=max_new,
                n_total=int(model_inputs["input_ids"].shape[0]),
                temperature=float(temperature),
                top_p=float(top_p) if top_p is not None else None,
                pad_token_id=int(self.tokenizer.pad_token_id),
                eos_token_id=int(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id is not None else None,
            )
            B0 = len(prompts)
            results: List[List[str]] = [[] for _ in range(B0)]
            for i in range(B0):
                for j in range(n):
                    results[i].append(flat[i * n + j])
            return results

        out_ids = self.model.generate(**model_inputs, **gen_kwargs)  # shape (B*n, seq_len)

        B = len(prompts)
        results: List[List[str]] = [[] for _ in range(B)]
        for i in range(B):
            for j in range(n):
                row = out_ids[i * n + j]
                gen_ids = row[prompt_len:]
                results[i].append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
        return results
