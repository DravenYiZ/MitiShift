from __future__ import annotations

import gc
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_audit.utils.jsonl import read_jsonl


@dataclass
class ReferenceFineTuneConfig:
    """Reference-LM fine-tuning for a strict DPDLLM-style baseline.

    DPDLLM relies on a reference LM that memorizes the detection texts.  This
    implementation therefore trains the reference LM on the detection corpus and
    fingerprints both the corpus and all training hyper-parameters.  If the
    corpus or any hyper-parameter changes, the checkpoint is rebuilt instead of
    silently reusing a stale weak reference model.
    """

    enabled: bool = True
    output_dir: Optional[str] = None
    train_field: str = "full_text"  # full_text | raw_text | prefix_postscript
    base_model_name: Optional[str] = None  # defaults to dpdllm.features.reference_model_name
    cache_dir: Optional[str] = None
    device: str = "cuda"
    dtype: str = "float32"  # training defaults to fp32 for stability
    max_length: int = 512
    # DPDLLM's reference model must memorize detection texts.  A 1-epoch
    # adaptation is usually too weak, so the default follows the official-style
    # memorization regime more closely.
    epochs: float = 15.0
    max_steps: int = 0  # 0 means no explicit cap
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    seed: int = 42
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True
    force: bool = False


CACHE_VERSION = "dpdllm_reference_finetune_v2_strict_memorization"


def _cfg(d: Mapping[str, Any] | None, *, fallback_model: str, fallback_cache_dir: Optional[str]) -> ReferenceFineTuneConfig:
    d = dict(d or {})
    known = {f.name for f in ReferenceFineTuneConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    out = ReferenceFineTuneConfig(**{k: v for k, v in d.items() if k in known})
    if not out.base_model_name:
        out.base_model_name = str(fallback_model)
    if not out.cache_dir:
        out.cache_dir = fallback_cache_dir
    return out


def _torch_dtype(dtype: str) -> Optional[torch.dtype]:
    d = str(dtype or "").lower().strip()
    if d in {"float16", "fp16", "half"}:
        return torch.float16
    if d in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if d in {"float32", "fp32"}:
        return torch.float32
    return None


def _sha256_texts(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(str(t).encode("utf-8", errors="ignore"))
        h.update(b"\n\0\n")
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _training_signature(cfg: ReferenceFineTuneConfig) -> Dict[str, Any]:
    # output_dir and force do not affect the learned model; everything else does
    # or may affect tokenizer/model loading and should invalidate the cache.
    d = asdict(cfg)
    d.pop("output_dir", None)
    d.pop("force", None)
    d["cache_version"] = CACHE_VERSION
    return d


def _extract_training_text(row: Mapping[str, Any], field: str) -> str:
    field = str(field or "full_text").strip()
    if field == "prefix_postscript":
        prefix = str(row.get("prefix", row.get("text", "")) or "")
        post = str(row.get("postscript", "") or "")
        return (prefix + post).strip()
    for k in [field, "full_text", "raw_text", "text"]:
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


class _LMDataset(Dataset):
    def __init__(self, texts: Sequence[str], tokenizer: Any, max_length: int):
        self.texts = [str(t) for t in texts if str(t).strip()]
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"][0]
        attn = enc["attention_mask"][0]
        labels = input_ids.clone()
        labels[attn == 0] = -100
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _checkpoint_cache_valid(meta_path: Path, out_dir: Path, *, text_hash: str, cfg: ReferenceFineTuneConfig, training_hash: str) -> bool:
    if not meta_path.exists() or not (out_dir / "config.json").exists():
        return False
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        old.get("cache_version") == CACHE_VERSION
        and old.get("text_sha256") == text_hash
        and old.get("base_model_name") == cfg.base_model_name
        and old.get("training_config_hash") == training_hash
    )


def maybe_finetune_reference_model(
    *,
    input_texts_jsonl: Path,
    run_dir: Path,
    feature_cfg: Mapping[str, Any],
    finetune_cfg: Mapping[str, Any] | None,
    force: bool = False,
) -> Optional[Path]:
    """Fine-tune and save the DPDLLM reference model, returning its directory.

    Returns None when reference fine-tuning is disabled.  Otherwise returns the
    checkpoint path that should be used as `dpdllm.features.reference_model_name`.
    """
    base_model = str(feature_cfg.get("reference_model_name", "gpt2"))
    fallback_cache = feature_cfg.get("cache_dir", None)
    cfg = _cfg(finetune_cfg, fallback_model=base_model, fallback_cache_dir=fallback_cache)
    if not bool(cfg.enabled):
        return None

    out_dir = Path(cfg.output_dir).expanduser() if cfg.output_dir else (run_dir / "dpdllm_reference_model_finetuned")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "reference_finetune_meta.json"

    rows = list(read_jsonl(input_texts_jsonl))
    texts = [_extract_training_text(r, cfg.train_field) for r in rows]
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise ValueError(f"No training texts found for reference fine-tuning in {input_texts_jsonl}")
    text_hash = _sha256_texts(texts)
    training_signature = _training_signature(cfg)
    training_hash = _sha256_json(training_signature)

    if (not force) and (not bool(cfg.force)) and _checkpoint_cache_valid(meta_path, out_dir, text_hash=text_hash, cfg=cfg, training_hash=training_hash):
        return out_dir

    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    device = torch.device(cfg.device if str(cfg.device) == "cuda" and torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(
        str(cfg.base_model_name),
        cache_dir=cfg.cache_dir,
        trust_remote_code=bool(cfg.trust_remote_code),
        use_fast=bool(cfg.use_fast_tokenizer),
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kwargs: Dict[str, Any] = {
        "cache_dir": cfg.cache_dir,
        "trust_remote_code": bool(cfg.trust_remote_code),
        "low_cpu_mem_usage": True,
    }
    td = _torch_dtype(cfg.dtype)
    if td is not None and device.type == "cuda":
        kwargs["torch_dtype"] = td
    model = AutoModelForCausalLM.from_pretrained(str(cfg.base_model_name), **kwargs)
    model.to(device)
    model.train()

    ds = _LMDataset(texts, tok, int(cfg.max_length))
    dl = DataLoader(ds, batch_size=max(1, int(cfg.batch_size)), shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    steps_per_epoch = max(1, math.ceil(len(dl) / max(1, int(cfg.grad_accum_steps))))
    total_steps = int(math.ceil(float(cfg.epochs) * steps_per_epoch))
    if int(cfg.max_steps) > 0:
        total_steps = min(total_steps, int(cfg.max_steps))
    warmup_steps = int(max(0, float(cfg.warmup_ratio)) * max(1, total_steps))

    def lr_scale(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        remain = max(0, total_steps - step)
        denom = max(1, total_steps - warmup_steps)
        return float(remain) / float(denom)

    global_step = 0
    accum = 0
    running_loss = 0.0
    running_tokens = 0
    opt.zero_grad(set_to_none=True)
    pbar = tqdm(total=total_steps, desc="dpdllm-ref-ft")
    try:
        epoch = 0
        while global_step < total_steps:
            epoch += 1
            for batch in dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss_raw = out.loss
                tokens = int((batch["labels"] != -100).sum().detach().cpu().item())
                running_loss += float(loss_raw.detach().cpu().item()) * max(1, tokens)
                running_tokens += max(1, tokens)
                loss = loss_raw / float(max(1, int(cfg.grad_accum_steps)))
                loss.backward()
                accum += 1
                if accum >= int(cfg.grad_accum_steps):
                    if float(cfg.max_grad_norm) > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.max_grad_norm))
                    scale = lr_scale(global_step)
                    for group in opt.param_groups:
                        group["lr"] = float(cfg.lr) * scale
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    global_step += 1
                    pbar.update(1)
                    if global_step >= total_steps:
                        break
            if epoch > max(1, int(math.ceil(float(cfg.epochs))) + 10):
                break
    finally:
        pbar.close()

    model.eval()
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    avg_train_loss = float(running_loss / max(1, running_tokens))
    try:
        train_ppl = float(math.exp(min(50.0, avg_train_loss)))
    except Exception:
        train_ppl = float("inf")
    meta = {
        "type": "dpdllm_reference_model_finetune",
        "cache_version": CACHE_VERSION,
        "base_model_name": str(cfg.base_model_name),
        "output_dir": str(out_dir),
        "input_texts_jsonl": str(input_texts_jsonl),
        "train_field": str(cfg.train_field),
        "num_texts": int(len(texts)),
        "text_sha256": text_hash,
        "training_config_hash": training_hash,
        "training_config": training_signature,
        "avg_train_loss": avg_train_loss,
        "train_ppl": train_ppl,
        "max_length": int(cfg.max_length),
        "epochs": float(cfg.epochs),
        "max_steps": int(cfg.max_steps),
        "batch_size": int(cfg.batch_size),
        "grad_accum_steps": int(cfg.grad_accum_steps),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "seed": int(cfg.seed),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        model.to("cpu")
    except Exception:
        pass
    del model
    del tok
    _cuda_cleanup()
    return out_dir
