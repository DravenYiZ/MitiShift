from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Set, List, Tuple

import torch
from tqdm import tqdm

from llm_audit.llm_clients.base import BaseLLMClient, GenerationConfig
from llm_audit.utils.dataclasses import dataclass_from_dict
from llm_audit.utils.jsonl import read_jsonl, append_jsonl


def _count_lines(p: Path) -> int:
    """Count lines for tqdm totals."""
    n = 0
    with p.open("r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def _read_existing_ids(p: Path) -> Set[str]:
    ids: Set[str] = set()
    if not p.exists():
        return ids
    for r in read_jsonl(p):
        i = r.get("id")
        if i is not None:
            ids.add(str(i))
    return ids


@dataclass
class SamplingConfig:
    max_new_tokens: int = 64
    n_suffixes: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    prompt_template: str = ""  # Optional, must contain '{text}' if non-empty.

    # Speed: micro-batch prompts for HF generation.
    # This does NOT change the algorithm; it improves GPU utilization.
    batch_size: int = 1


def _apply_template(text: str, tmpl: str) -> str:
    tmpl = str(tmpl or "")
    if not tmpl:
        return text
    if "{text}" not in tmpl:
        raise ValueError("sampling.prompt_template must contain '{text}' placeholder")
    return tmpl.format(text=text)


def _batched(xs: List[Any], bs: int):
    bs = max(1, int(bs))
    for i in range(0, len(xs), bs):
        yield xs[i : i + bs]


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


def _safe_generate_batch(
    client: BaseLLMClient,
    prompts: List[str],
    gen_cfg: GenerationConfig,
    *,
    use_batch: bool,
) -> List[List[str]]:
    """Generate a prompt batch with length checks and recursive OOM fallback.

    Large HF generations can OOM depending on prompt length / n_suffixes /
    max_new_tokens. This helper tries the configured batch first, then splits the
    batch recursively on CUDA OOM. It also refuses silent truncation by checking
    that exactly one output list is returned per prompt.
    """
    if not prompts:
        return []

    try:
        if use_batch:
            # type: ignore[attr-defined]
            out = client.generate_batch(prompts, gen_cfg)
        else:
            out = [client.generate(p, gen_cfg) for p in prompts]

        if len(out) != len(prompts):
            raise RuntimeError(
                f"generate returned {len(out)} outputs for {len(prompts)} prompts"
            )
        return out

    except RuntimeError as e:
        msg = str(e).lower()
        is_oom = ("out of memory" in msg) or ("cuda" in msg and "memory" in msg)
        if (not is_oom) or len(prompts) <= 1:
            raise

        _cuda_cleanup()
        mid = max(1, len(prompts) // 2)
        return (
            _safe_generate_batch(client, prompts[:mid], gen_cfg, use_batch=use_batch)
            + _safe_generate_batch(client, prompts[mid:], gen_cfg, use_batch=use_batch)
        )


def sample_pairs(
    client: BaseLLMClient,
    input_jsonl: Path,
    output_pairs_jsonl: Path,
    cfg: Dict[str, Any],
    *,
    limit: Optional[int] = None,
    force: bool = False,
) -> None:
    """Generate suffixes for each input text and write pairs JSONL.

    - Supports resume: if output exists and force=False, previously generated IDs are skipped.
    - Writes incrementally to allow safe interruption.
    - Uses prompt micro-batching when the client supports generate_batch().
    - If force=True, the old output is deleted before appending to avoid mixed files.
    """
    scfg = dataclass_from_dict(SamplingConfig, (cfg or {}))
    output_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if force and output_pairs_jsonl.exists():
        output_pairs_jsonl.unlink()

    existing = set() if force else _read_existing_ids(output_pairs_jsonl)
    total = _count_lines(input_jsonl)
    if limit is not None:
        total = min(total, int(limit))

    gen_cfg = GenerationConfig(
        max_new_tokens=int(scfg.max_new_tokens),
        n_suffixes=int(scfg.n_suffixes),
        temperature=float(scfg.temperature),
        top_p=float(scfg.top_p),
    )

    # Read rows but avoid holding huge strings in memory: store only minimal fields.
    rows: List[Tuple[str, int, str, str]] = []
    seen = 0
    for r in read_jsonl(input_jsonl):
        if limit is not None and seen >= int(limit):
            break
        seen += 1

        rid = str(r.get("id", seen - 1))
        if rid in existing:
            continue

        raw_text = str(r.get("raw_text", r.get("text", "")))
        src_text = str(r.get("text", ""))
        prompt_text = _apply_template(src_text, scfg.prompt_template)
        rows.append((rid, int(r.get("label", 0)), prompt_text, raw_text))

    pbar = tqdm(total=len(rows), desc="sampling")

    use_batch = hasattr(client, "generate_batch")
    bs = max(1, int(getattr(scfg, "batch_size", 1) or 1))

    for chunk in _batched(rows, bs):
        prompts = [x[2] for x in chunk]
        suffix_lists = _safe_generate_batch(
            client,
            prompts,
            gen_cfg,
            use_batch=bool(use_batch),
        )

        out_rows = []
        for (rid, label, prompt_text, raw_text), suffixes in zip(chunk, suffix_lists):
            out_rows.append(
                {
                    "id": rid,
                    "label": int(label),
                    "text": prompt_text,
                    "raw_text": raw_text,
                    "suffixes": suffixes,
                }
            )
            existing.add(rid)

        append_jsonl(output_pairs_jsonl, out_rows)
        pbar.update(len(chunk))

    pbar.close()
