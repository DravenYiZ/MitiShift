from __future__ import annotations

import hashlib
import os

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from llm_audit.llm_clients.base import BaseLLMClient, GenerationConfig
from llm_audit.utils.jsonl import append_jsonl, read_jsonl
from llm_audit.utils.seed import set_seed


_PAIRED_RNG_FALLBACK_WARNED = False


@dataclass
class EnvView:
    """A training-time environment view used only to fit the correction module.

    The view is implemented as a *prefix* prepended to the raw continuation text.
    The prefix must NOT change the continuation boundary: the original text (or perturbed_text)
    appears at the end of the prompt and generation continues from the end of that text.

    IMPORTANT:
      - These views MUST be used only for correction module calibration/training.
      - Test-time evaluation must use the baseline reference view (View R).
    """

    name: str
    prefix: str

    def make_prompt(self, text: str) -> str:
        return f"{self.prefix}{text}"


def _existing_ids(jsonl_path: Path) -> Set[str]:
    """Collect already-generated ids from an output jsonl for resume."""
    if not jsonl_path.exists():
        return set()
    ids: Set[str] = set()
    for r in read_jsonl(jsonl_path):
        if "id" in r:
            ids.add(str(r["id"]))
    return ids


def _coerce_generation_config(
    *,
    gen_cfg: Optional[GenerationConfig] = None,
    n_suffixes: Optional[int] = None,
    decode_kwargs: Optional[Dict[str, Any]] = None,
) -> GenerationConfig:
    """Build a GenerationConfig from possibly legacy inputs.

    Preferred path: pass `gen_cfg`.
    Legacy path: `n_suffixes` + free-form `decode_kwargs`.
    """
    cfg = gen_cfg if gen_cfg is not None else GenerationConfig()

    # Respect explicit n_suffixes first.
    if n_suffixes is not None:
        cfg.n_suffixes = int(n_suffixes)
        cfg.n = int(n_suffixes)

    if decode_kwargs:
        # Common key aliases.
        if "max_new_tokens" in decode_kwargs:
            cfg.max_new_tokens = int(decode_kwargs["max_new_tokens"])  # type: ignore[assignment]
        elif "max_tokens" in decode_kwargs:
            cfg.max_new_tokens = int(decode_kwargs["max_tokens"])  # type: ignore[assignment]
        elif "max_new" in decode_kwargs:
            cfg.max_new_tokens = int(decode_kwargs["max_new"])  # type: ignore[assignment]

        if "temperature" in decode_kwargs:
            cfg.temperature = float(decode_kwargs["temperature"])  # type: ignore[assignment]

        if "top_p" in decode_kwargs:
            cfg.top_p = float(decode_kwargs["top_p"])  # type: ignore[assignment]

        if "stop" in decode_kwargs:
            cfg.stop = decode_kwargs["stop"]  # type: ignore[assignment]

        # Some callers use generic `n`.
        if "n" in decode_kwargs and n_suffixes is None:
            cfg.n_suffixes = int(decode_kwargs["n"])  # type: ignore[assignment]
            cfg.n = int(cfg.n_suffixes)

    # Ensure invariants even if fields changed.
    cfg.__post_init__()
    return cfg


def _generate_batch_compat(target: BaseLLMClient, prompts: List[str], cfg: GenerationConfig) -> List[List[str]]:
    """Generate a batch of N suffixes per prompt.

    Preferred: `target.generate_batch(prompts, cfg)`.
    Fallback: call `target.generate(prompt, cfg)` per prompt.
    """
    gen_batch = getattr(target, "generate_batch", None)
    if callable(gen_batch):
        return gen_batch(prompts, cfg)  # type: ignore[misc]

    out: List[List[str]] = []
    for p in prompts:
        out.append(list(target.generate(p, cfg)))
    return out




def _paired_seed(*, base_seed: int, sample_id: str, kind: str, salt: str) -> int:
    """Derive a deterministic per-sample RNG seed for paired generation.

    Goal: for the same (sample_id, kind), every env view uses the same RNG stream,
    making env-induced differences less contaminated by sampling noise.

    Notes:
      - Uses SHA256 for a stable cross-platform hash.
      - Returns a 31-bit positive int (safe for numpy/torch/random).
    """
    msg = f"{salt}|{kind}|{int(base_seed)}|{sample_id}".encode("utf-8")
    h = hashlib.sha256(msg).digest()
    seed = int.from_bytes(h[:8], "little", signed=False) % (2**31 - 1)
    return int(seed) if seed > 0 else 1


def _generate_batch_paired_rng(
    target: BaseLLMClient,
    prompts: List[str],
    ids: List[str],
    cfg: GenerationConfig,
    *,
    base_seed: int,
    kind: str,
    salt: str,
) -> List[List[str]]:
    """Generate with deterministic per-sample seeds, preferably batched.

    If the target client supports passing per-sample seeds to generate_batch()
    (e.g., HFCausalClient with per_sample_seeds), we keep GPU batching while
    ensuring each sample uses a stable RNG stream keyed by (sample_id, kind).

    Fallback: per-prompt generate() with global seeding (slower).
    """
    if len(prompts) != len(ids):
        raise ValueError(f"paired_rng: prompts/ids length mismatch: {len(prompts)} != {len(ids)}")

    seeds = [
        _paired_seed(base_seed=base_seed, sample_id=str(sid), kind=str(kind), salt=str(salt))
        for sid in ids
    ]

    gen_batch = getattr(target, "generate_batch", None)
    if callable(gen_batch):
        try:
            # type: ignore[misc] - optional extended kwarg
            return gen_batch(prompts, cfg, per_sample_seeds=seeds)  # pyright: ignore[reportCallIssue]
        except TypeError:
            # Client doesn't accept per_sample_seeds; fall back.
            pass
        except Exception as e:
            # Any runtime incompatibility (e.g., generator device mismatch on sharded models)
            # will fall back to per-sample generation. Warn once so slowdowns are visible.
            global _PAIRED_RNG_FALLBACK_WARNED
            if not _PAIRED_RNG_FALLBACK_WARNED:
                _PAIRED_RNG_FALLBACK_WARNED = True
                if os.environ.get('LLM_AUDIT_PAIRED_RNG_DEBUG', '0') not in ('0', '', 'false', 'False'):
                    raise
                print(f'[paired_rng] batched path failed ({type(e).__name__}: {e}); falling back to per-sample generation. Set LLM_AUDIT_PAIRED_RNG_DEBUG=1 to raise.', flush=True)
            pass

    out: List[List[str]] = []
    for sid, p in zip(ids, prompts):
        seed = _paired_seed(base_seed=base_seed, sample_id=str(sid), kind=str(kind), salt=str(salt))
        set_seed(int(seed))
        out.append(list(target.generate(p, cfg)))
    return out
def _normalize_id(x: Any) -> str:
    return str(x)


def _filter_rows_by_ids(
    *,
    rows: Iterable[Dict[str, Any]],
    allowed_ids: Optional[Sequence[str]] = None,
    banned_ids: Optional[Sequence[str]] = None,
    context: str,
) -> List[Dict[str, Any]]:
    """Hard filter rows by allowed/banned id sets, with fail-fast guarantees.

    This is used to enforce TrainNeg-only constraints and to prevent leakage of GT ids.
    """
    # NOTE: read_jsonl() returns an iterator/generator; we may iterate multiple times here.
    # Materialize to a list to avoid exhausting the iterator and silently producing empty outputs.
    rows = list(rows)

    banned: Set[str] = set(map(_normalize_id, banned_ids)) if banned_ids is not None else set()
    allowed: Optional[Set[str]] = set(map(_normalize_id, allowed_ids)) if allowed_ids is not None else None

    # First, ensure no banned ids are present in the source rows if allowed is None.
    # If allowed is provided, we only check banned among allowed-selected rows below.
    if allowed is None and banned:
        for r in rows:
            rid = _normalize_id(r.get("id"))
            if rid in banned:
                raise RuntimeError(f"[{context}] Found banned id={rid} in source rows. Refusing to proceed.")

    if allowed is None:
        return rows

    # Build id -> row (keep first occurrence, but also detect duplicates for safety)
    seen: Set[str] = set()
    dup: Set[str] = set()
    for r in rows:
        rid = _normalize_id(r.get("id"))
        if rid in seen:
            dup.add(rid)
        seen.add(rid)
    if dup:
        # Duplicates in source are a strong signal of corrupted cache / mixed runs.
        raise RuntimeError(f"[{context}] Duplicate ids detected in source rows (e.g., {sorted(list(dup))[:5]}).")

    missing = allowed - seen
    if missing:
        # Fail-fast: silently dropping ids biases calibration / breaks reproducibility.
        ex = ", ".join(sorted(list(missing))[:8])
        raise RuntimeError(f"[{context}] Missing {len(missing)} allowed ids in source rows. Examples: {ex}")

    out: List[Dict[str, Any]] = []
    for r in rows:
        rid = _normalize_id(r.get("id"))
        if rid not in allowed:
            continue
        if banned and rid in banned:
            raise RuntimeError(f"[{context}] Allowed set contains banned id={rid}. Refusing to proceed.")
        out.append(r)

    return out


def generate_pairs_for_env(
    *,
    env: EnvView,
    input_jsonl: Path,
    out_pairs_original_jsonl: Path,
    target: BaseLLMClient,
    gen_cfg: Optional[GenerationConfig] = None,
    # Paired RNG: if enabled, use per-sample id-derived seeds so env views share RNG streams.
    paired_rng: bool = False,
    paired_rng_base_seed: int = 0,
    paired_rng_salt: str = 'mitishift_paired_rng_v1',
    # Legacy params (kept for backward compatibility; prefer gen_cfg)
    n_suffixes: Optional[int] = None,
    decode_kwargs: Optional[Dict[str, Any]] = None,
    max_batch: int,
    # NEW: hard id guards (TrainNeg-only / no-GT leakage)
    allowed_ids: Optional[Sequence[str]] = None,
    banned_ids: Optional[Sequence[str]] = None,
    resume: bool = True,
) -> None:
    """Generate suffixes for original texts under an environment view.

    Output schema (compatible with build_features; extra keys ignored):
      {id,label,text,raw_text,prompt,suffixes,env}

    IMPORTANT:
      - `text` is always the *raw continuation* (NO prefix).
      - `prompt` is the wrapped prompt actually sent to the model.
      - If `allowed_ids` is provided, this function will FAIL if any allowed id is missing
        from `input_jsonl` (to avoid silent bias / cache mixing).
    """
    out_pairs_original_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_ids(out_pairs_original_jsonl) if resume else set()

    rows = read_jsonl(input_jsonl)
    # Hard guards (TrainNeg-only, no leakage)
    rows = _filter_rows_by_ids(
        rows=rows,
        allowed_ids=allowed_ids,
        banned_ids=banned_ids,
        context=f"generate_pairs_for_env:{env.name}",
    )

    todo = [r for r in rows if _normalize_id(r.get("id")) not in done]
    if not todo:
        return

    cfg = _coerce_generation_config(gen_cfg=gen_cfg, n_suffixes=n_suffixes, decode_kwargs=decode_kwargs)
    max_batch = int(max_batch)

    for i in range(0, len(todo), max_batch):
        chunk = todo[i : i + max_batch]
        raw_texts = [str(r.get("text", "")) for r in chunk]
        prompts = [env.make_prompt(t) for t in raw_texts]

        do_paired = bool(paired_rng) and float(getattr(cfg, 'temperature', 0.0) or 0.0) > 0.0
        if do_paired:
            ids_chunk = [_normalize_id(r.get('id')) for r in chunk]
            outs = _generate_batch_paired_rng(
                target, prompts, ids_chunk, cfg,
                base_seed=int(paired_rng_base_seed),
                kind='orig',
                salt=str(paired_rng_salt),
            )
        else:
            outs = _generate_batch_compat(target, prompts, cfg)

        out_rows: List[Dict[str, Any]] = []
        for r, suf, txt in zip(chunk, outs, raw_texts):
            rid = _normalize_id(r.get("id"))
            if banned_ids is not None and rid in set(map(_normalize_id, banned_ids)):
                raise RuntimeError(f"[generate_pairs_for_env:{env.name}] Banned id reached at emit: {rid}")

            out_rows.append(
                {
                    "id": rid,
                    "label": int(r.get("label", 0)),
                    "text": txt,  # raw continuation text (no prefix)
                    "raw_text": r.get("raw_text", txt),
                    "prompt": env.make_prompt(txt),
                    "suffixes": suf,
                    "env": env.name,
                }
            )
        append_jsonl(out_pairs_original_jsonl, out_rows)


def generate_pairs_perturbed_for_env(
    *,
    env: EnvView,
    baseline_pairs_perturbed_jsonl: Path,
    out_pairs_perturbed_jsonl: Path,
    target: BaseLLMClient,
    gen_cfg: Optional[GenerationConfig] = None,
    # Paired RNG: if enabled, use per-sample id-derived seeds so env views share RNG streams.
    paired_rng: bool = False,
    paired_rng_base_seed: int = 0,
    paired_rng_salt: str = 'mitishift_paired_rng_v1',
    # Legacy params (kept for backward compatibility; prefer gen_cfg)
    n_suffixes: Optional[int] = None,
    decode_kwargs: Optional[Dict[str, Any]] = None,
    max_batch: int,
    allowed_ids: Optional[Sequence[str]] = None,
    banned_ids: Optional[Sequence[str]] = None,
    resume: bool = True,
) -> None:
    """Generate suffixes for perturbed texts under an environment view.

    Reuses the *exact* perturbed_text/changes from the baseline reference view,
    so environment differences come ONLY from the view prefix.

    Output schema (compatible with build_features):
      {id,label,text,raw_text,perturbed_text,changes,prompt,suffixes_perturbed,env}

    IMPORTANT:
      - `text` and `perturbed_text` do NOT include the prefix.
      - If `allowed_ids` is provided, this function FAILS if any allowed id is missing
        from the baseline perturbed pairs file (prevents silent bias).
    """
    out_pairs_perturbed_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_ids(out_pairs_perturbed_jsonl) if resume else set()

    rows = read_jsonl(baseline_pairs_perturbed_jsonl)
    rows = _filter_rows_by_ids(
        rows=rows,
        allowed_ids=allowed_ids,
        banned_ids=banned_ids,
        context=f"generate_pairs_perturbed_for_env:{env.name}",
    )

    todo = [r for r in rows if _normalize_id(r.get("id")) not in done]
    if not todo:
        return

    # Validate required keys for strict reuse of perturbations.
    for r in todo[: min(len(todo), 50)]:
        if "perturbed_text" not in r and "text" not in r:
            raise RuntimeError(
                f"[generate_pairs_perturbed_for_env:{env.name}] Missing both perturbed_text and text for id={r.get('id')}"
            )
        if "changes" not in r:
            # changes should exist in baseline perturbed file; if not, cache is likely wrong/mixed.
            raise RuntimeError(
                f"[generate_pairs_perturbed_for_env:{env.name}] Missing changes for id={r.get('id')}. "
                "Baseline perturbed cache may be corrupted or incompatible."
            )

    cfg = _coerce_generation_config(gen_cfg=gen_cfg, n_suffixes=n_suffixes, decode_kwargs=decode_kwargs)
    max_batch = int(max_batch)

    for i in range(0, len(todo), max_batch):
        chunk = todo[i : i + max_batch]
        pert = [str(r.get("perturbed_text", r.get("text", ""))) for r in chunk]
        prompts = [env.make_prompt(t) for t in pert]

        do_paired = bool(paired_rng) and float(getattr(cfg, 'temperature', 0.0) or 0.0) > 0.0
        if do_paired:
            ids_chunk = [_normalize_id(r.get('id')) for r in chunk]
            outs = _generate_batch_paired_rng(
                target, prompts, ids_chunk, cfg,
                base_seed=int(paired_rng_base_seed),
                kind='pert',
                salt=str(paired_rng_salt),
            )
        else:
            outs = _generate_batch_compat(target, prompts, cfg)

        out_rows: List[Dict[str, Any]] = []
        for r, suf, ptxt in zip(chunk, outs, pert):
            rid = _normalize_id(r.get("id"))
            if banned_ids is not None and rid in set(map(_normalize_id, banned_ids)):
                raise RuntimeError(f"[generate_pairs_perturbed_for_env:{env.name}] Banned id reached at emit: {rid}")

            base_text = str(r.get("text", ""))
            out_rows.append(
                {
                    "id": rid,
                    "label": int(r.get("label", 0)),
                    "text": base_text,
                    "raw_text": r.get("raw_text", base_text),
                    "perturbed_text": ptxt,
                    "changes": r.get("changes", []),
                    "prompt": env.make_prompt(ptxt),
                    "suffixes_perturbed": suf,
                    "env": env.name,
                }
            )
        append_jsonl(out_pairs_perturbed_jsonl, out_rows)