from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from llm_audit.utils.hf_device import prepare_inputs_for_hf_model, model_uses_device_map


@dataclass
class EncoderExtractorConfig:
    """
    Backward-compatible config: encode encoder last_hidden_state mean pooled.
    """
    model_dir: str
    max_len: int = 256
    batch_size: int = 16
    device: str = "cuda"


def _safe_load_tokenizer(model_dir: str, fallback_name: str = "bert-base-uncased"):
    try:
        return AutoTokenizer.from_pretrained(model_dir)
    except KeyError:
        # e.g., NatConfig / deprecated configs where TOKENIZER_MAPPING lacks an entry
        return AutoTokenizer.from_pretrained(fallback_name)
    except Exception:
        return AutoTokenizer.from_pretrained(fallback_name)


def encode_mean_last_hidden(texts: List[str], cfg: EncoderExtractorConfig) -> np.ndarray:
    tok = _safe_load_tokenizer(cfg.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_dir)

    base_device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if not model_uses_device_map(model):
        try:
            model.to(base_device)
        except Exception as e:
            # If a CUDA device was explicitly requested, do NOT silently fall back to CPU.
            if isinstance(base_device, torch.device) and base_device.type == "cuda":
                raise RuntimeError(
                    f"[mapper] Failed to move model '{cfg.model_dir}' to {base_device}. "
                    f"Set a smaller batch_size, use fp16/bf16, or free GPU memory (e.g., unload the target LLM)."
                ) from e
            raise

    model.eval()

    vecs: List[np.ndarray] = []
    bs = int(cfg.batch_size)

    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            enc = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(cfg.max_len),
            )
            inputs = prepare_inputs_for_hf_model(enc, model, fallback=base_device)
            hs = model.get_encoder()(**inputs).last_hidden_state  # [B, T, H]

            attn = inputs.get("attention_mask")
            if attn is None:
                attn = torch.ones(hs.shape[:2], dtype=torch.long, device=hs.device)

            mask = attn.unsqueeze(-1)  # [B, T, 1]
            summed = (hs * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1)
            mean = (summed / denom).detach().cpu().numpy()
            vecs.append(mean)

    if len(vecs) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(vecs, axis=0).astype(np.float32)


# === VeilProbe paper-style mapping feature extraction ===

MappingRep = Literal["full", "full-lt", "ll", "llt"]


@dataclass
class MappingFeatureConfig:
    model_dir: str
    max_src_len: int = 256
    max_tgt_len: int = 256
    batch_size: int = 16
    device: str = "cuda"
    representation: MappingRep = "full"  # Full / Full-LT / LL / LLT
    tokenizer_fallback: str = "bert-base-uncased"


def _pool_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(h.dtype)
    summed = (h * m).sum(dim=1)
    denom = m.sum(dim=1).clamp_min(1.0)
    return summed / denom


def _pool_last_token(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lengths = mask.long().sum(dim=1).clamp_min(1)
    idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
    return h.gather(dim=1, index=idx).squeeze(1)


def _stack_layers(
    layers: Tuple[torch.Tensor, ...],
    mask: torch.Tensor,
    mode: Literal["mean", "lt"],
    keep: Literal["all", "last"],
) -> torch.Tensor:
    if keep == "last":
        layers = (layers[-1],)
    pooled = []
    for h in layers:
        pooled.append(_pool_mean(h, mask) if mode == "mean" else _pool_last_token(h, mask))
    return torch.cat(pooled, dim=-1)


def _shift_right_fallback(
    labels: torch.Tensor,
    pad_token_id: int,
    decoder_start_token_id: int,
) -> torch.Tensor:
    # labels: [B, T], may contain -100
    x = labels.clone()
    x[x == -100] = pad_token_id
    out = torch.full_like(x, fill_value=pad_token_id)
    out[:, 0] = decoder_start_token_id
    if out.size(1) > 1:
        out[:, 1:] = x[:, :-1]
    return out


def _prepare_decoder_input_ids(model, labels: torch.Tensor, tok) -> torch.Tensor:
    # Prefer official API when available
    if hasattr(model, "prepare_decoder_input_ids_from_labels"):
        try:
            return model.prepare_decoder_input_ids_from_labels(labels=labels)
        except Exception:
            pass

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ds_id = getattr(model.config, "decoder_start_token_id", None)
    if ds_id is None:
        # For BERT2BERT scratch we set this to [CLS]; if missing, fall back to pad_id
        ds_id = pad_id

    if hasattr(model, "_shift_right"):
        try:
            return model._shift_right(labels)
        except Exception:
            pass

    return _shift_right_fallback(labels, pad_token_id=int(pad_id), decoder_start_token_id=int(ds_id))


def extract_mapping_features(
    src_texts: List[str],
    tgt_texts: List[str],
    cfg: MappingFeatureConfig,
) -> np.ndarray:
    """
    Extract mapping features from a seq2seq mapping model (VeilProbe Table 6 variants).
    """
    assert len(src_texts) == len(tgt_texts), "src_texts and tgt_texts must align"

    tok = _safe_load_tokenizer(cfg.model_dir, fallback_name=str(cfg.tokenizer_fallback))
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_dir)

    base_device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if not model_uses_device_map(model):
        try:
            model.to(base_device)
        except Exception as e:
            # If a CUDA device was explicitly requested, do NOT silently fall back to CPU.
            if isinstance(base_device, torch.device) and base_device.type == "cuda":
                raise RuntimeError(
                    f"[mapper] Failed to move model '{cfg.model_dir}' to {base_device}. "
                    f"Set a smaller batch_size, use fp16/bf16, or free GPU memory (e.g., unload the target LLM)."
                ) from e
            raise

    model.eval()

    rep = str(cfg.representation).lower().strip()
    if rep not in {"full", "full-lt", "ll", "llt"}:
        raise ValueError(f"Unknown mapping feature representation: {cfg.representation}")

    pool_mode: Literal["mean", "lt"] = "mean" if rep in {"full", "ll"} else "lt"
    keep: Literal["all", "last"] = "all" if rep in {"full", "full-lt"} else "last"

    out: List[np.ndarray] = []
    bs = int(cfg.batch_size)

    with torch.no_grad():
        for i in range(0, len(src_texts), bs):
            s_batch = src_texts[i : i + bs]
            t_batch = tgt_texts[i : i + bs]

            enc = tok(
                s_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(cfg.max_src_len),
            )
            dec = tok(
                t_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(cfg.max_tgt_len),
            )

            enc_in = prepare_inputs_for_hf_model(enc, model, fallback=base_device)
            dec_in = prepare_inputs_for_hf_model(dec, model, fallback=base_device)

            input_ids = enc_in["input_ids"]
            attention_mask = enc_in.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=input_ids.device)

            labels = dec_in["input_ids"].clone()
            if tok.pad_token_id is not None:
                labels[labels == tok.pad_token_id] = -100

            decoder_input_ids = _prepare_decoder_input_ids(model, labels, tok)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
            decoder_attention_mask = (decoder_input_ids != pad_id).long()
            if decoder_attention_mask.size(1) > 0:
                decoder_attention_mask[:, 0] = 1

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )

            enc_hs = outputs.encoder_hidden_states
            dec_hs = outputs.decoder_hidden_states
            if enc_hs is None or dec_hs is None:
                raise RuntimeError("Hidden states missing: ensure output_hidden_states=True")

            fe = _stack_layers(enc_hs, attention_mask, pool_mode, keep)
            fd = _stack_layers(dec_hs, decoder_attention_mask, pool_mode, keep)
            z = torch.cat([fe, fd], dim=-1).detach().cpu().numpy().astype(np.float32)
            out.append(z)

    if len(out) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(out, axis=0)
