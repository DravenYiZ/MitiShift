from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import torch

from llm_audit.data.datasets import prepare_dataset
from llm_audit.dpdllm.mitishift import maybe_run_dpdllm_mitishift
from llm_audit.dpdllm.features import build_dpdllm_features
from llm_audit.dpdllm.reference_tuning import maybe_finetune_reference_model
from llm_audit.llm_clients.factory import create_target_client
from llm_audit.utils.config import dump_config
from llm_audit.utils.jsonl import read_jsonl, write_jsonl
from llm_audit.utils.seed import set_seed
from llm_audit.veilprobe.classifier.train import train_protonet
from llm_audit.llm_clients.base import GenerationConfig
from llm_audit.utils.jsonl import append_jsonl


def _apply_thread_limits(max_threads: int) -> None:
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(k, str(int(max_threads)))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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


def _release_target_client(target: Any) -> None:
    """Aggressively release target-model GPU memory, including device_map=auto models."""
    if target is None:
        _cuda_cleanup()
        return
    try:
        if hasattr(target, "model"):
            try:
                delattr(target, "model")
            except Exception:
                try:
                    target.model = None
                except Exception:
                    pass
        if hasattr(target, "tokenizer"):
            try:
                delattr(target, "tokenizer")
            except Exception:
                try:
                    target.tokenizer = None
                except Exception:
                    pass
    finally:
        try:
            del target
        except Exception:
            pass
        _cuda_cleanup()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _repair_jsonl_tail(path: Path) -> int:
    if not path.exists():
        return 0
    good: List[str] = []
    bad = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                json.loads(s)
                good.append(s)
            except Exception:
                bad += 1
    if bad:
        backup = path.with_suffix(path.suffix + ".bad_backup")
        if backup.exists():
            backup.unlink()
        path.rename(backup)
        with path.open("w", encoding="utf-8") as f:
            for s in good:
                f.write(s + "\n")
        print(f"[resume] repaired {bad} invalid JSONL line(s) in {path}", flush=True)
    return bad


def _read_id_stats(path: Path) -> Tuple[Set[str], Set[str]]:
    ids, dups = set(), set()
    if not path.exists():
        return ids, dups
    for r in read_jsonl(path):
        rid = r.get("id")
        if rid is None:
            continue
        s = str(rid)
        if s in ids:
            dups.add(s)
        ids.add(s)
    return ids, dups


def _split_prefix_postscript(text: str, cfg: Mapping[str, Any]) -> Tuple[str, str]:
    """Split a detection text into DPDLLM prefix and true postscript.

    DPDLLM detects memorization by prompting the target LLM with the prefix and
    auditing the generated postscript.  The true postscript is saved for
    provenance/reference-model fine-tuning, but target sampling never sees it.
    """
    text = str(text or "").strip()
    if not text:
        return "", ""
    ratio = float(cfg.get("prefix_ratio", cfg.get("split_ratio", 0.5)))
    ratio = max(0.05, min(0.95, ratio))
    max_prefix_words = cfg.get("max_prefix_words", None)
    min_prefix_words = int(cfg.get("min_prefix_words", 8))
    min_postscript_words = int(cfg.get("min_postscript_words", 8))

    words = text.split()
    if len(words) >= max(2, min_prefix_words + min_postscript_words):
        k = int(round(len(words) * ratio))
        if max_prefix_words is not None:
            try:
                k = min(k, int(max_prefix_words))
            except Exception:
                pass
        k = max(min_prefix_words, min(k, len(words) - min_postscript_words))
        return " ".join(words[:k]).strip(), " ".join(words[k:]).strip()

    # Fallback for very short passages: character split with non-empty sides.
    k = int(round(len(text) * ratio))
    k = max(1, min(k, max(1, len(text) - 1)))
    return text[:k].strip(), text[k:].strip()


def _build_input_texts(dataset_storage_dir: Path, out_jsonl: Path, *, split_cfg: Mapping[str, Any], force: bool = False) -> None:
    """Build DPDLLM prefix/postscript input rows with globally unique ids.

    Some paper-aligned datasets, especially BookTection/DE-COP exports, use the
    book title as the row id.  Multiple passages from the same book therefore
    share the same raw id (e.g., "1984_-_George_Orwell").  The run-level id
    must be unique because it is used for resume logic, GT splits, paired RNG,
    calibration alignment, and feature maps.

    We keep the original dataset id in `source_id`, and append a deterministic
    occurrence suffix only when that raw id appears more than once inside the
    same split.  This preserves readability while making every row unique and
    stable across reruns as long as the local dataset order is unchanged.
    """
    if out_jsonl.exists() and not force:
        _, dups = _read_id_stats(out_jsonl)
        if not dups:
            return
        print(
            f"[DPDLLM] existing input_texts has duplicate ids; rebuilding with occurrence-stable ids, examples={list(sorted(dups))[:5]}",
            flush=True,
        )

    rows = []
    for split_name, label in [("members", 1), ("nonmembers", 0)]:
        p = dataset_storage_dir / f"{split_name}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset file: {p}")

        raw_rows = list(read_jsonl(p))
        base_ids: List[str] = []
        for i, r in enumerate(raw_rows):
            base_ids.append(str(r.get("id", i)))
        total_counts: Dict[str, int] = {}
        for bid in base_ids:
            total_counts[bid] = total_counts.get(bid, 0) + 1
        seen_counts: Dict[str, int] = {}

        for i, r in enumerate(raw_rows):
            base_id = base_ids[i]
            occ = seen_counts.get(base_id, 0)
            seen_counts[base_id] = occ + 1
            if total_counts.get(base_id, 0) > 1:
                run_id = f"{split_name}:{base_id}::seg{occ:05d}"
            else:
                run_id = f"{split_name}:{base_id}"

            full_text = str(r.get("raw_text", r.get("text", "")))
            prefix, postscript = _split_prefix_postscript(full_text, split_cfg)
            rows.append(
                {
                    "id": run_id,
                    "source_id": base_id,
                    "source_row_index": int(i),
                    "source_occurrence": int(occ),
                    "text": prefix,
                    "prefix": prefix,
                    "postscript": postscript,
                    "full_text": full_text,
                    "raw_text": full_text,
                    "label": int(label),
                    "dpdllm_split": {
                        "prefix_ratio": float(split_cfg.get("prefix_ratio", split_cfg.get("split_ratio", 0.5))),
                        "prefix_words": int(len(prefix.split())),
                        "postscript_words": int(len(postscript.split())),
                    },
                }
            )

    # Defensive final check before writing: downstream paired RNG and feature maps
    # require one-to-one ids.
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})[:10]
        raise RuntimeError(f"Internal error: generated duplicate input ids: {dups}")
    write_jsonl(out_jsonl, rows)


def _choose_ground_truth_ids(pairs_jsonl: Path, gt_total: int, seed: int) -> Dict[str, List[str]]:
    rows = list(read_jsonl(pairs_jsonl))
    pos = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 1]
    neg = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 0]
    rnd = random.Random(int(seed))
    rnd.shuffle(pos)
    rnd.shuffle(neg)
    per_class = max(1, int(gt_total) // 2)
    return {"pos_ids": pos[:per_class], "neg_ids": neg[:per_class]}


def _sha256_prefix(path: Path, prefix_bytes: int = 1_048_576) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(int(prefix_bytes)))
    st = path.stat()
    return {"exists": True, "path": str(path), "size": int(st.st_size), "mtime": float(st.st_mtime), "sha256_prefix": h.hexdigest()}


def _write_run_manifest(run_dir: Path, cfg: Dict[str, Any], artifacts: Dict[str, Path], extra: Dict[str, Any]) -> None:
    out = {
        "created_at_unix": time.time(),
        "run_dir": str(run_dir),
        "pipeline": "dpdllm_mitishift",
        "artifacts": {k: _sha256_prefix(v) for k, v in artifacts.items()},
        "notes": extra,
    }
    _write_json(run_dir / "run_manifest.json", out)

def _batched(xs: List[Any], bs: int):
    bs = max(1, int(bs))
    for i in range(0, len(xs), bs):
        yield xs[i : i + bs]


def _derive_paired_seed(*, base_seed: int, sample_id: str, salt: str) -> int:
    msg = f"{salt}|dpdllm_generation|{int(base_seed)}|{sample_id}".encode("utf-8")
    h = hashlib.sha256(msg).digest()
    seed = int.from_bytes(h[:8], "little", signed=False) % (2**31 - 1)
    return int(seed) if seed > 0 else 1


def _apply_prompt_template(text: str, tmpl: str) -> str:
    tmpl = str(tmpl or "")
    if not tmpl:
        return text
    if "{text}" not in tmpl:
        raise ValueError("sampling.prompt_template must contain {text}")
    return tmpl.format(text=text)


def _safe_generate_batch_paired(
    target: Any,
    prompts: List[str],
    ids: List[str],
    gen_cfg: GenerationConfig,
    *,
    use_batch: bool,
    base_seed: int,
    salt: str,
) -> List[List[str]]:
    if not prompts:
        return []
    seeds = [_derive_paired_seed(base_seed=base_seed, sample_id=str(i), salt=str(salt)) for i in ids]
    try:
        if use_batch and hasattr(target, "generate_batch"):
            try:
                out = target.generate_batch(prompts, gen_cfg, per_sample_seeds=seeds)  # type: ignore[misc]
            except TypeError:
                out = []
                for seed, prompt in zip(seeds, prompts):
                    set_seed(int(seed))
                    out.append(list(target.generate(prompt, gen_cfg)))
        else:
            out = []
            for seed, prompt in zip(seeds, prompts):
                set_seed(int(seed))
                out.append(list(target.generate(prompt, gen_cfg)))
        if len(out) != len(prompts):
            raise RuntimeError(f"generate returned {len(out)} outputs for {len(prompts)} prompts")
        return out
    except RuntimeError as e:
        msg = str(e).lower()
        is_oom = ("out of memory" in msg) or ("cuda" in msg and "memory" in msg)
        if (not is_oom) or len(prompts) <= 1:
            raise
        _cuda_cleanup()
        mid = max(1, len(prompts) // 2)
        return _safe_generate_batch_paired(target, prompts[:mid], ids[:mid], gen_cfg, use_batch=use_batch, base_seed=base_seed, salt=salt) + _safe_generate_batch_paired(target, prompts[mid:], ids[mid:], gen_cfg, use_batch=use_batch, base_seed=base_seed, salt=salt)


def sample_dpdllm_prefix_pairs(
    *,
    target: Any,
    input_jsonl: Path,
    output_pairs_jsonl: Path,
    cfg: Mapping[str, Any],
    seed: int,
    force: bool = False,
) -> None:
    """Sample target generated postscripts from DPDLLM prefixes.

    Unlike generic continuation sampling, this function expects input rows whose
    `text` field is the prefix and whose `postscript/full_text` fields preserve
    the original detection text.  When paired_rng is enabled, the same per-sample
    RNG stream is used later for all calibration views, reducing sampling-noise
    contamination in view-induced deltas.
    """
    output_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if force and output_pairs_jsonl.exists():
        output_pairs_jsonl.unlink()

    existing, _ = _read_id_stats(output_pairs_jsonl)
    rows: List[Tuple[str, int, str, str, str, str, str]] = []
    tmpl = str(cfg.get("prompt_template", "{text}") or "{text}")
    for r in read_jsonl(input_jsonl):
        rid = str(r.get("id"))
        if rid in existing:
            continue
        prefix = str(r.get("prefix", r.get("text", "")) or "")
        prompt = _apply_prompt_template(prefix, tmpl)
        rows.append(
            (
                rid,
                int(r.get("label", 0)),
                prompt,
                prefix,
                str(r.get("postscript", "") or ""),
                str(r.get("full_text", r.get("raw_text", prefix)) or ""),
                str(r.get("source_id", rid)),
            )
        )

    gen_cfg = GenerationConfig(
        max_new_tokens=int(cfg.get("max_new_tokens", 128)),
        n_suffixes=int(cfg.get("n_suffixes", cfg.get("n", 1))),
        temperature=float(cfg.get("temperature", 0.0)),
        top_p=float(cfg.get("top_p", 1.0)),
    )
    use_batch = hasattr(target, "generate_batch")
    bs = max(1, int(cfg.get("batch_size", 1) or 1))
    paired = bool(cfg.get("paired_rng", True))
    salt = str(cfg.get("paired_rng_salt", "dpdllm_v1"))

    from tqdm import tqdm
    pbar = tqdm(total=len(rows), desc="dpdllm-prefix-sampling")
    for chunk in _batched(rows, bs):
        ids = [x[0] for x in chunk]
        prompts = [x[2] for x in chunk]
        if paired:
            suffix_lists = _safe_generate_batch_paired(target, prompts, ids, gen_cfg, use_batch=bool(use_batch), base_seed=int(seed), salt=salt)
        else:
            # Unpaired fallback, kept only for debugging/ablation.
            if use_batch:
                suffix_lists = target.generate_batch(prompts, gen_cfg)  # type: ignore[misc]
            else:
                suffix_lists = [list(target.generate(p, gen_cfg)) for p in prompts]
        out_rows = []
        for (rid, label, prompt, prefix, postscript, full_text, source_id), suffixes in zip(chunk, suffix_lists):
            out_rows.append(
                {
                    "id": rid,
                    "label": int(label),
                    "text": prompt,
                    "prompt": prompt,
                    "prefix": prefix,
                    "postscript": postscript,
                    "full_text": full_text,
                    "raw_text": full_text,
                    "source_id": source_id,
                    "suffixes": suffixes,
                    "dpdllm_protocol": "prefix_to_generated_postscript",
                    "paired_rng": bool(paired),
                    "paired_rng_salt": salt if paired else None,
                }
            )
        append_jsonl(output_pairs_jsonl, out_rows)
        pbar.update(len(chunk))
    pbar.close()


def run_step1_dpdllm(cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    run = cfg.get("run", {}) or {}
    seed = int(run.get("seed", 42))
    set_seed(seed)
    _apply_thread_limits(int(run.get("max_threads", 16)))

    artifact_root = Path(str(run.get("artifact_root", "runs"))).expanduser()
    run_name = str(run.get("name", "dpdllm_run"))
    run_dir = artifact_root / run_name
    _ensure_dir(run_dir)

    ds_cfg = cfg.get("dataset", {}) or {}
    dataset_storage_dir = Path(str(ds_cfg.get("storage_dir", run_dir / "datasets"))).expanduser()
    _ensure_dir(dataset_storage_dir)
    if force or not ((dataset_storage_dir / "members.jsonl").exists() and (dataset_storage_dir / "nonmembers.jsonl").exists()):
        prepare_dataset(cfg, force=force)

    generated_dir = run_dir / "generated"
    pairs_dir = run_dir / "pairs"
    features_dir = run_dir / "features"
    classifier_dir = run_dir / "classifier"
    for d in [generated_dir, pairs_dir, features_dir, classifier_dir]:
        _ensure_dir(d)

    input_texts = generated_dir / "input_texts.jsonl"
    pairs_original = pairs_dir / "pairs_original.jsonl"
    gt_json = run_dir / "ground_truth.json"
    features_jsonl = features_dir / "features.jsonl"

    split_cfg = ((cfg.get("dpdllm", {}) or {}).get("prefix_postscript", {}) or {})
    _build_input_texts(dataset_storage_dir, input_texts, split_cfg=split_cfg, force=force)

    # DPDLLM requires the reference LM to memorize the detection texts.  We
    # fine-tune it once on prefix+postscript/full detection texts, then use the
    # saved checkpoint for all baseline and calibration feature extraction.
    dpdllm_cfg = cfg.setdefault("dpdllm", {})
    features_cfg = dpdllm_cfg.setdefault("features", {})
    ft_dir = maybe_finetune_reference_model(
        input_texts_jsonl=input_texts,
        run_dir=run_dir,
        feature_cfg=features_cfg,
        finetune_cfg=dpdllm_cfg.get("reference_finetune", {}) or {},
        force=force,
    )
    if ft_dir is not None:
        features_cfg.setdefault("base_reference_model_name", features_cfg.get("reference_model_name", "gpt2"))
        features_cfg["reference_model_name"] = str(ft_dir)
        dpdllm_cfg["features"] = features_cfg
        cfg["dpdllm"] = dpdllm_cfg

    # Persist the resolved config after reference fine-tuning rewrites the
    # reference_model_name to the run-local checkpoint path.
    dump_config(run_dir / "config_resolved.yaml", cfg)

    if pairs_original.exists():
        _repair_jsonl_tail(pairs_original)
    expected_ids, input_dups = _read_id_stats(input_texts)
    if input_dups:
        raise RuntimeError(f"input_texts has duplicate ids: {list(sorted(input_dups))[:5]}")
    original_ids, original_dups = _read_id_stats(pairs_original) if pairs_original.exists() and not force else (set(), set())
    if original_dups:
        raise RuntimeError(f"pairs_original has duplicate ids: {list(sorted(original_dups))[:5]}")
    extra = original_ids - expected_ids
    missing = expected_ids - original_ids
    if extra and not force:
        raise RuntimeError(f"pairs_original contains stale ids: {list(sorted(extra))[:5]}")

    if force or (not pairs_original.exists()) or missing:
        print(f"[DPDLLM] sampling original outputs: expected={len(expected_ids)} done={len(original_ids)} missing={len(missing)}", flush=True)
        target = create_target_client(cfg)
        try:
            sample_dpdllm_prefix_pairs(
                target=target,
                input_jsonl=input_texts,
                output_pairs_jsonl=pairs_original,
                cfg=cfg.get("sampling", {}) or {},
                seed=seed,
                force=force,
            )
        finally:
            _release_target_client(target)
    else:
        print(f"[DPDLLM] original sampling skipped: complete ({len(original_ids)}/{len(expected_ids)})", flush=True)

    gt_cfg = cfg.get("ground_truth", {}) or {}
    if force or not gt_json.exists():
        _write_json(gt_json, _choose_ground_truth_ids(pairs_original, int(gt_cfg.get("total", 100)), seed))

    build_dpdllm_features(
        pairs_jsonl=pairs_original,
        out_features_jsonl=features_jsonl,
        cfg=(cfg.get("dpdllm", {}) or {}).get("features", {}),
        force=force,
    )
    _cuda_cleanup()

    metrics = train_protonet(
        features_jsonl=features_jsonl,
        ground_truth_json=gt_json,
        out_dir=classifier_dir,
        cfg=cfg.get("classifier", {}) or {},
        force=force,
    )

    mitishift = maybe_run_dpdllm_mitishift(
        run_cfg=cfg,
        run_dir=run_dir,
        input_texts_jsonl=input_texts,
        gt_json=gt_json,
        baseline_features_jsonl=features_jsonl,
    )
    if mitishift is not None:
        metrics = {**metrics, "mitishift": mitishift}

    artifacts = {
        "config_resolved.yaml": run_dir / "config_resolved.yaml",
        "generated/input_texts.jsonl": input_texts,
        "dpdllm_reference_model_finetuned/meta": run_dir / "dpdllm_reference_model_finetuned" / "reference_finetune_meta.json",
        "pairs/pairs_original.jsonl": pairs_original,
        "ground_truth.json": gt_json,
        "features/features.jsonl": features_jsonl,
        "features/features_meta.json": features_dir / "features_meta.json",
        "classifier/metrics.json": classifier_dir / "metrics.json",
        "mitishift/P_final.npz": run_dir / "mitishift" / "P_final.npz",
        "mitishift/metrics_corrected.json": run_dir / "mitishift" / "metrics_corrected.json",
    }
    _write_run_manifest(run_dir, cfg, artifacts, {"force": bool(force), "seed": seed, "mitishift_enabled": bool(((cfg.get("mitishift_correction") or cfg.get("mitishift", {})) or {}).get("enabled", False))})
    return metrics
