from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import re
import torch

from llm_audit.llm_clients.hf_client import HFCausalClient
from llm_audit.utils.hf_device import prepare_inputs_for_hf_model

from .ot_interpreter import OTInterpreter, OTInterpreterConfig


@dataclass
class WordScore:
    word: str
    start: int
    end: int
    score: float


def _extract_offsets(enc) -> List[Tuple[int, int]]:
    offsets = enc.get("offset_mapping")
    if offsets is not None and isinstance(offsets, torch.Tensor):
        return [(int(a), int(b)) for a, b in offsets[0].tolist()]
    return []


def _compute_token_saliency_grad(client: HFCausalClient, text: str, max_len: int = 256):
    """Legacy (non-paper) gradient saliency."""
    tok = client.tokenizer
    model = client.model

    enc = tok(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=int(max_len),
        return_offsets_mapping=True,
    )

    offsets_list = _extract_offsets(enc)
    if not offsets_list:
        offsets_list = []

    inputs = prepare_inputs_for_hf_model(enc, model, fallback=torch.device("cpu"))
    input_ids = inputs["input_ids"]
    attn = inputs.get("attention_mask", None)

    if not offsets_list:
        offsets_list = [(0, 0)] * int(input_ids.shape[1])

    labels = input_ids.clone()
    if tok.eos_token_id is not None:
        labels[:, -1] = int(tok.eos_token_id)

    model.zero_grad(set_to_none=True)

    emb_layer = model.get_input_embeddings()
    emb = emb_layer(input_ids)
    emb.retain_grad()

    with torch.enable_grad():
        out = model(
            inputs_embeds=emb,
            attention_mask=attn,
            labels=labels,
            return_dict=True,
        )
        out.loss.backward()

    sal = torch.norm(emb.grad, dim=-1).detach().cpu().numpy()[0].tolist()
    return sal, offsets_list


def _compute_token_saliency_ot(client: HFCausalClient, text: str, cfg: Dict[str, Any], max_len: int = 256):
    """Paper-aligned OT-based importance with speed-oriented approximations."""
    tok = client.tokenizer
    model = client.model

    enc = tok(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=int(max_len),
        return_offsets_mapping=True,
    )
    offsets_list = _extract_offsets(enc)
    if not offsets_list:
        offsets_list = []

    inputs = prepare_inputs_for_hf_model(enc, model, fallback=torch.device("cpu"))
    input_ids = inputs["input_ids"]
    attn = inputs.get("attention_mask", torch.ones_like(input_ids))

    if not offsets_list:
        offsets_list = [(0, 0)] * int(input_ids.shape[1])

    dcfg = OTInterpreterConfig()  # defaults already reflect the speed plan

    icfg = OTInterpreterConfig(
        distance=str(cfg.get("ot_distance", cfg.get("distance", dcfg.distance))),
        num_beams=int(cfg.get("ot_num_beams", cfg.get("num_beams", dcfg.num_beams))),
        num_new_tokens=int(cfg.get("ot_num_new_tokens", cfg.get("num_new_tokens", dcfg.num_new_tokens))),
        beams_batch_size=int(cfg.get("ot_beams_batch_size", cfg.get("beams_batch_size", 0) or 0)),
        preselect_k=int(cfg.get("ot_preselect_k", cfg.get("preselect_k", dcfg.preselect_k))),
        topp=float(cfg.get("ot_topp", cfg.get("topp", dcfg.topp))),
        topk=int(cfg.get("ot_topk", cfg.get("topk", dcfg.topk))),
        ipot_beta=float(cfg.get("ot_ipot_beta", cfg.get("ipot_beta", dcfg.ipot_beta))),
        ipot_max_iter=int(cfg.get("ot_ipot_max_iter", cfg.get("ipot_max_iter", dcfg.ipot_max_iter))),
        ipot_L=int(cfg.get("ot_ipot_L", cfg.get("ipot_L", dcfg.ipot_L))),
    )

    # A1: enforce beams_batch_size == num_beams unless user explicitly overrides with a larger value.
    if icfg.beams_batch_size < icfg.num_beams:
        icfg.beams_batch_size = icfg.num_beams

    interpreter = OTInterpreter(
        model=model,
        tokenizer=tok,
        unknown_token_id=int(cfg.get("ot_unknown_token_id", getattr(tok, "unk_token_id", 0) or 0)),
    )

    model.eval()
    scores = interpreter.interpret_ours(input_ids=input_ids, attention_mask=attn, cfg=icfg)

    # defensive alignment
    L = int(input_ids.shape[1])
    if len(scores) != L:
        scores = (scores + [0.0] * L)[:L]

    return scores, offsets_list


def compute_token_saliency(
    client: HFCausalClient,
    text: str,
    cfg: Optional[Dict[str, Any]] = None,
    max_len: int = 256,
):
    """Compute token-level importance scores."""
    cfg = cfg or {}
    method = str(cfg.get("importance_method", "ot")).lower().strip()

    if method in {"ot", "optimal_transport", "veilprobe_main"}:
        return _compute_token_saliency_ot(client, text, cfg, max_len=max_len)

    return _compute_token_saliency_grad(client, text, max_len=max_len)


def aggregate_to_words(text: str, token_saliency: List[float], offsets: List[Tuple[int, int]]):
    ws: List[WordScore] = []
    for m in re.finditer(r"[A-Za-z][A-Za-z\-']+", text):
        ws.append(WordScore(m.group(0), m.start(), m.end(), 0.0))

    for t_idx, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        ts = float(token_saliency[t_idx]) if t_idx < len(token_saliency) else 0.0
        for w in ws:
            if not (e <= w.start or s >= w.end):
                if ts > w.score:
                    w.score = ts
    return ws
