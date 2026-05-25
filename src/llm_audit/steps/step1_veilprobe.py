from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
from tqdm import tqdm

from llm_audit.data.datasets import load_dataset, prepare_dataset
from llm_audit.mitishift.pipeline import maybe_run_mitishift
from llm_audit.llm_clients.base import GenerationConfig
from llm_audit.llm_clients.factory import create_proxy_clients, create_target_client
from llm_audit.utils.config import dump_config
from llm_audit.utils.dataclasses import dataclass_from_dict
from llm_audit.utils.jsonl import append_jsonl, read_jsonl, write_jsonl
from llm_audit.utils.seed import set_seed
from llm_audit.veilprobe.classifier.train import train_protonet
from llm_audit.veilprobe.features.build import FeatureBuildConfig, build_features
from llm_audit.veilprobe.mapper.train import MapperTrainConfig, train_mapper
from llm_audit.veilprobe.perturbation.perturb import perturb_text_multi
from llm_audit.veilprobe.perturbation.synonyms import (
    get_masklm_suggester,
    clear_masklm_suggester_cache,
)
from llm_audit.veilprobe.sampling import sample_pairs


def _apply_thread_limits(max_threads: int) -> None:
    """Conservative thread limits for shared servers."""
    max_threads = int(max_threads)
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(k, str(max_threads))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _cuda_cleanup() -> None:
    """Release Python references + CUDA cache to avoid cross-stage GPU OOM."""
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


def _repair_jsonl_tail(path: Path) -> int:
    """Drop invalid JSONL lines before resume.

    Interrupted writes can leave a partial tail line. This helper keeps every
    valid JSON object and rewrites the file only if invalid lines are found.
    """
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

    if bad > 0:
        backup = path.with_suffix(path.suffix + ".bad_backup")
        try:
            if backup.exists():
                backup.unlink()
            path.rename(backup)
        except Exception:
            pass
        with path.open("w", encoding="utf-8") as f:
            for s in good:
                f.write(s + "\n")
        print(f"[resume] repaired {bad} invalid JSONL line(s) in {path}", flush=True)
    return int(bad)


def _read_id_stats(path: Path) -> Tuple[Set[str], Set[str]]:
    """Return (unique_ids, duplicate_ids) for a JSONL file with an id field."""
    ids: Set[str] = set()
    dups: Set[str] = set()
    if not path.exists():
        return ids, dups
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = obj.get("id", None)
            if rid is None:
                continue
            rid_s = str(rid)
            if rid_s in ids:
                dups.add(rid_s)
            ids.add(rid_s)
    return ids, dups


def _safe_generate_batch(target: Any, prompts: List[str], gen_cfg: GenerationConfig, *, use_batch: bool) -> List[List[str]]:
    """Generate perturbed suffixes with length checks and recursive OOM fallback."""
    if not prompts:
        return []
    try:
        if use_batch:
            out = target.generate_batch(prompts, gen_cfg)  # type: ignore[attr-defined]
        else:
            out = [target.generate(p, gen_cfg) for p in prompts]
        if len(out) != len(prompts):
            raise RuntimeError(f"Stage3 generate returned {len(out)} outputs for {len(prompts)} prompts")
        return out
    except RuntimeError as e:
        msg = str(e).lower()
        is_oom = ("out of memory" in msg) or ("cuda" in msg and "memory" in msg)
        if (not is_oom) or len(prompts) <= 1:
            raise
        _cuda_cleanup()
        mid = max(1, len(prompts) // 2)
        return (
            _safe_generate_batch(target, prompts[:mid], gen_cfg, use_batch=use_batch)
            + _safe_generate_batch(target, prompts[mid:], gen_cfg, use_batch=use_batch)
        )


def _stage3_cleanup(target: Any = None, proxies: Any = None, shared_suggester: Any = None) -> None:
    """Aggressively release Stage 3 target/proxy/MaskLM resources."""
    try:
        if shared_suggester is not None and hasattr(shared_suggester, "release"):
            shared_suggester.release(
                clear_local_cache=True,
                delete_model=True,
                empty_cuda_cache=False,
            )
    except Exception as e:
        print(f"[cleanup] shared_suggester.release failed: {e}", flush=True)

    try:
        released = clear_masklm_suggester_cache(delete_models=True, empty_cuda_cache=False)
        if released:
            print(f"[cleanup] released {released} cached MaskLMSuggester instance(s)", flush=True)
    except Exception as e:
        print(f"[cleanup] clear_masklm_suggester_cache failed: {e}", flush=True)

    for obj_name, obj in (("target", target), ("proxies", proxies)):
        try:
            if isinstance(obj, (list, tuple)):
                for x in obj:
                    try:
                        if hasattr(x, "model"):
                            x.model.to("cpu")
                    except Exception:
                        pass
            elif obj is not None and hasattr(obj, "model"):
                obj.model.to("cpu")
        except Exception as e:
            print(f"[cleanup] moving {obj_name} model(s) to CPU failed: {e}", flush=True)

    _cuda_cleanup()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_prefix(path: Path, prefix_bytes: int = 1_048_576) -> Dict[str, Any]:
    """Lightweight file fingerprint to catch common resume/mixing mistakes."""
    if not path.exists():
        return {"exists": False, "path": str(path)}
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(int(prefix_bytes)))
    return {
        "exists": True,
        "path": str(path),
        "size": int(st.st_size),
        "mtime": float(st.st_mtime),
        "sha256_prefix": h.hexdigest(),
        "sha256_prefix_bytes": int(prefix_bytes),
    }


def _write_run_manifest(run_dir: Path, cfg: Dict[str, Any], artifacts: Dict[str, Path], extra: Dict[str, Any]) -> None:
    """Write a reproducibility manifest without mutating baseline behavior."""
    manifest_path = run_dir / "run_manifest.json"
    resolved_cfg_path = run_dir / "config_resolved.yaml"

    env_keys = [
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "TOKENIZERS_PARALLELISM",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]
    env = {k: os.environ.get(k) for k in env_keys if os.environ.get(k) is not None}

    out: Dict[str, Any] = {
        "created_at_unix": time.time(),
        "run_dir": str(run_dir),
        "config_resolved_yaml": _sha256_prefix(resolved_cfg_path) if resolved_cfg_path.exists() else {"exists": False},
        "artifacts": {k: _sha256_prefix(v) for k, v in artifacts.items()},
        "env": env,
        "notes": extra,
    }

    if manifest_path.exists():
        try:
            prev = _read_json(manifest_path)
            out["previous"] = prev
        except Exception:
            pass

    _write_json(manifest_path, out)


def _read_existing_ids(path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not path.exists():
        return ids

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            rid = obj.get("id", None)
            if rid is not None:
                ids.add(str(rid))
    return ids


def _build_input_texts(dataset_storage_dir: Path, out_jsonl: Path, *, force: bool) -> None:
    """Create the unified input_texts.jsonl consumed by VeilProbe sampling.

    IMPORTANT (DE-COP arXivTection):
    HF rows often reuse a paper/resource-level id. If that id is reused as the
    sample id, resume/dedup logic can skip many rows and leave an incomplete
    pairs_original.jsonl.

    Use a row-unique id and keep the source id separately for traceability.

    Output schema:
      {"id": str, "source_id": str|None, "text": str, "raw_text": str, "label": 0/1}
    """
    if out_jsonl.exists() and not force:
        return

    members_path, nonmembers_path = load_dataset(dataset_storage_dir)
    members = list(read_jsonl(members_path))
    nonmembers = list(read_jsonl(nonmembers_path))

    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(members + nonmembers):
        base_id = r.get("id", None)
        base_id = str(base_id) if base_id is not None else None

        uid = f"{base_id}__{i}" if base_id else str(i)

        text = str(r.get("text", ""))
        raw_text = str(r.get("raw_text", text))
        rows.append(
            {
                "id": uid,
                "source_id": base_id,
                "text": text,
                "raw_text": raw_text,
                "label": int(r.get("label", 0)),
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_jsonl, rows)


def _choose_ground_truth_ids(pairs_jsonl: Path, gt_total: int, seed: int) -> Dict[str, List[str]]:
    rows = list(read_jsonl(pairs_jsonl))
    pos = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 1]
    neg = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 0]

    rnd = random.Random(int(seed))
    rnd.shuffle(pos)
    rnd.shuffle(neg)

    per_class = max(1, int(gt_total) // 2)
    pos_ids = pos[:per_class]
    neg_ids = neg[:per_class]
    return {"pos_ids": pos_ids, "neg_ids": neg_ids}


def run_step1(cfg: Dict[str, Any], force: bool = False) -> Dict[str, float]:
    run = cfg.get("run", {}) or {}
    seed = int(run.get("seed", 42))
    set_seed(seed)
    _apply_thread_limits(int(run.get("max_threads", 16)))

    artifact_root = Path(str(run.get("artifact_root", "runs"))).expanduser()
    run_name = str(run.get("name", "step1_run"))
    run_dir = artifact_root / run_name
    _ensure_dir(run_dir)

    dump_config(run_dir / "config_resolved.yaml", cfg)

    ds_cfg = cfg.get("dataset", {}) or {}
    dataset_storage_dir = Path(str(ds_cfg.get("storage_dir", run_dir / "datasets"))).expanduser()
    _ensure_dir(dataset_storage_dir)

    if force or not (
        (dataset_storage_dir / "members.jsonl").exists() and (dataset_storage_dir / "nonmembers.jsonl").exists()
    ):
        prepare_dataset(cfg, force=force)

    generated_dir = run_dir / "generated"
    pairs_dir = run_dir / "pairs"
    mapper_dir = run_dir / "mapper"
    feat_dir = run_dir / "features"
    clf_dir = run_dir / "classifier"
    for d in [generated_dir, pairs_dir, mapper_dir, feat_dir, clf_dir]:
        _ensure_dir(d)

    input_texts = generated_dir / "input_texts.jsonl"
    pairs_original = pairs_dir / "pairs_original.jsonl"
    pairs_perturbed = pairs_dir / "pairs_perturbed.jsonl"
    gt_json = run_dir / "ground_truth.json"
    features_jsonl = feat_dir / "features.jsonl"

    # --- 1) build inputs ---
    _build_input_texts(dataset_storage_dir, input_texts, force=force)

    # --- 2) sampling (original) ---
    # Resume is based on exact IDs, not merely file existence. This avoids the
    # common failure mode where an interrupted pairs_original.jsonl exists but is
    # incomplete and the rest of the pipeline silently runs on a partial dataset.
    if pairs_original.exists():
        _repair_jsonl_tail(pairs_original)

    expected_input_ids, input_dups = _read_id_stats(input_texts)
    if input_dups:
        raise RuntimeError(f"input_texts has duplicate ids; examples={list(sorted(input_dups))[:5]}")

    original_ids, original_dups = _read_id_stats(pairs_original) if pairs_original.exists() and not force else (set(), set())
    if original_dups:
        raise RuntimeError(
            f"pairs_original has duplicate ids; this usually means an old --force run appended to an existing file. "
            f"Examples={list(sorted(original_dups))[:5]}"
        )

    extra_original = original_ids - expected_input_ids
    missing_original = expected_input_ids - original_ids
    if extra_original and not force:
        raise RuntimeError(
            f"pairs_original contains stale ids not present in input_texts. "
            f"Examples={list(sorted(extra_original))[:5]}. Use a clean run dir or --force after backing up."
        )

    if force or (not pairs_original.exists()) or missing_original:
        print(
            f"[Step1] Stage2 original sampling start/resume: expected={len(expected_input_ids)}, "
            f"done={len(original_ids)}, missing={len(missing_original)}, out={pairs_original}",
            flush=True,
        )
        target = create_target_client(cfg)
        try:
            sample_pairs(
                target,
                input_jsonl=input_texts,
                output_pairs_jsonl=pairs_original,
                cfg=(cfg.get("sampling", {}) or {}),
                limit=None,
                force=force,
            )
        finally:
            try:
                if hasattr(target, "model"):
                    target.model.to("cpu")
            except Exception:
                pass
            target = None
            _cuda_cleanup()
    else:
        print(
            f"[Step1] Stage2 original sampling skipped: already complete ({len(original_ids)}/{len(expected_input_ids)})",
            flush=True,
        )

    # --- 3) perturb + sampling (perturbed) ---
    if pairs_original.exists():
        _repair_jsonl_tail(pairs_original)
    if pairs_perturbed.exists():
        _repair_jsonl_tail(pairs_perturbed)

    rows_o = list(read_jsonl(pairs_original))
    total = len(rows_o)
    expected_ids = {str(r.get("id")) for r in rows_o}

    if force and pairs_perturbed.exists():
        pairs_perturbed.unlink()

    existing, duplicate_perturbed = _read_id_stats(pairs_perturbed) if pairs_perturbed.exists() and not force else (set(), set())
    if duplicate_perturbed:
        raise RuntimeError(
            f"pairs_perturbed has duplicate ids; examples={list(sorted(duplicate_perturbed))[:5]}. "
            f"Please repair/delete the file or restart with a clean run dir."
        )

    extra_perturbed = existing - expected_ids
    missing_perturbed = expected_ids - existing
    if extra_perturbed and not force:
        raise RuntimeError(
            f"pairs_perturbed contains stale ids not present in pairs_original. "
            f"Examples={list(sorted(extra_perturbed))[:5]}. Use a clean run dir or --force after backing up."
        )

    if (not pairs_perturbed.exists()) or force or missing_perturbed:
        print(
            f"[Step1] Stage3 perturb+sampling start/resume: total={total}, already_done={len(existing)}, "
            f"missing={len(missing_perturbed)}, out={pairs_perturbed}",
            flush=True,
        )

        target = None
        proxies = None
        shared_suggester = None
        stage3_t_perturb = 0.0
        stage3_t_generate = 0.0
        pending: List[Dict[str, Any]] = []

        try:
            target = create_target_client(cfg)
            proxies = create_proxy_clients(cfg)

            samp = cfg.get("sampling", {}) or {}
            gen_cfg = GenerationConfig(
                max_new_tokens=int(samp.get("max_new_tokens", 512)),
                n_suffixes=int(samp.get("n_suffixes", 3)),
                temperature=float(samp.get("temperature", 0.0)),
                top_p=float(samp.get("top_p", 1.0)),
            )
            pert_cfg = cfg.get("perturbation", {}) or {}
            # Make synonym selection reproducible and seed-controlled.
            run_seed = int((cfg.get("run", {}) or {}).get("seed", 0) or 0)
            if isinstance(pert_cfg, dict):
                pert_cfg = dict(pert_cfg)
                pert_cfg.setdefault("syn_seed", run_seed)

            batch_size = int((cfg.get("sampling", {}) or {}).get("batch_size", 1) or 1)
            batch_size = max(1, batch_size)
            use_batch = hasattr(target, "generate_batch")

            # Preload a shared context-MLM suggester once. The try/finally below
            # guarantees that both this local reference and the module-level cache
            # are released before mapper/features/mitishift stages start.
            strategy = str((pert_cfg or {}).get("synonym_strategy", "wordnet")).strip().lower()
            if strategy in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"}:
                shared_suggester = get_masklm_suggester(
                    model_name=str(pert_cfg.get("masklm_model", "bert-base-uncased")),
                    device=str(pert_cfg.get("masklm_device", pert_cfg.get("proxy_device", "auto"))),
                    batch_size=int(pert_cfg.get("masklm_batch_size", 32)),
                    cache_size=int(pert_cfg.get("masklm_cache_size", 200000)),
                    silent=bool(pert_cfg.get("masklm_silent", True)),
                )
                print(
                    f"[Step1] Stage3 context_mlm ready: device={getattr(shared_suggester, 'device', 'unknown')}, "
                    f"batch_size={getattr(shared_suggester, 'batch_size', 'unknown')}, "
                    f"cache_size={getattr(shared_suggester, 'cache_size', 'unknown')}",
                    flush=True,
                )

            def _flush_pending() -> None:
                nonlocal pending, stage3_t_generate
                if not pending:
                    return
                pert_prompts = [x["perturbed_text"] for x in pending]
                _t_gen0 = time.time()
                suf_lists = _safe_generate_batch(
                    target,
                    pert_prompts,
                    gen_cfg,
                    use_batch=bool(use_batch),
                )
                stage3_t_generate += time.time() - _t_gen0

                out_rows = []
                for item, suffixes_perturbed in zip(pending, suf_lists):
                    out_rows.append(
                        {
                            "id": item["id"],
                            "label": item["label"],
                            "text": item["text"],
                            "raw_text": item["raw_text"],
                            "suffixes_perturbed": suffixes_perturbed,
                            "perturbed_text": item["perturbed_text"],
                            "changes": item["changes"],
                        }
                    )
                    existing.add(item["id"])

                append_jsonl(pairs_perturbed, out_rows)
                pending = []

            for r in tqdm(rows_o, desc="perturb+sampling", total=total):
                rid = str(r.get("id"))
                if rid in existing:
                    continue

                prompt_text = str(r.get("text", ""))
                _t_pert0 = time.time()
                pert_text, changes = perturb_text_multi(
                    prompt_text,
                    proxies,
                    pert_cfg,
                    row_id=rid,
                    suggester=shared_suggester,
                )
                stage3_t_perturb += time.time() - _t_pert0

                pending.append(
                    {
                        "id": rid,
                        "label": int(r.get("label", 0)),
                        "text": str(r.get("text", "")),
                        "raw_text": str(r.get("raw_text", r.get("text", ""))),
                        "perturbed_text": pert_text,
                        "changes": changes,
                    }
                )

                if len(pending) >= batch_size:
                    _flush_pending()

            _flush_pending()
            print(
                f"[Step1] Stage3 perturb+sampling done: wrote={len(existing)}/{total} rows to {pairs_perturbed}; "
                f"time_perturb={stage3_t_perturb:.1f}s, time_generate={stage3_t_generate:.1f}s",
                flush=True,
            )

        finally:
            _stage3_cleanup(target=target, proxies=proxies, shared_suggester=shared_suggester)
            target = None
            proxies = None
            shared_suggester = None
            _cuda_cleanup()
    else:
        print(
            f"[Step1] Stage3 perturb+sampling skipped: already complete ({len(existing)}/{total})",
            flush=True,
        )

    _cuda_cleanup()

    # --- 4) mapper training ---
    mcfg = dataclass_from_dict(MapperTrainConfig, (cfg.get("mapper", {}) or {}))
    train_mapper(pairs_original, pairs_perturbed, mapper_dir, mcfg, force=force)
    _cuda_cleanup()

    # --- 5) choose ground truth split ---
    gt_cfg = cfg.get("ground_truth", {}) or {}
    gt_total = int(gt_cfg.get("total", 50))
    if force or not gt_json.exists():
        gt = _choose_ground_truth_ids(pairs_original, gt_total=gt_total, seed=seed)
        _write_json(gt_json, gt)

    # --- 6) build features (baseline) ---
    fcfg = dataclass_from_dict(FeatureBuildConfig, (cfg.get("features", {}) or {}))
    build_features(
        pairs_original_jsonl=pairs_original,
        pairs_perturbed_jsonl=pairs_perturbed,
        mapper_dir=mapper_dir,
        out_features_jsonl=features_jsonl,
        cfg=fcfg,
        device=str(run.get("device", "cuda")),
        ground_truth_json=gt_json,
    )
    _cuda_cleanup()

    # --- 7) train classifier (baseline) ---
    ccfg = cfg.get("classifier", {}) or {}
    metrics = train_protonet(
        features_jsonl=features_jsonl,
        ground_truth_json=gt_json,
        out_dir=clf_dir,
        cfg=ccfg,
        force=force,
    )

    # --- 8) optional MitiShift correction ---
    mitishift = maybe_run_mitishift(
        run_cfg=cfg,
        run_dir=run_dir,
        input_texts_jsonl=input_texts,
        gt_json=gt_json,
        baseline_pairs_perturbed_jsonl=pairs_perturbed,
        baseline_features_jsonl=features_jsonl,
        baseline_mapper_dir=mapper_dir,
    )

    if mitishift is not None:
        metrics = {**(metrics or {}), "mitishift": mitishift}

    # --- 9) write manifest (non-invasive) ---
    artifacts = {
        "config_resolved.yaml": run_dir / "config_resolved.yaml",
        "dataset/members.jsonl": dataset_storage_dir / "members.jsonl",
        "dataset/nonmembers.jsonl": dataset_storage_dir / "nonmembers.jsonl",
        "generated/input_texts.jsonl": input_texts,
        "pairs/pairs_original.jsonl": pairs_original,
        "pairs/pairs_perturbed.jsonl": pairs_perturbed,
        "ground_truth.json": gt_json,
        "features/features.jsonl": features_jsonl,
        "features/critical_dims.json": feat_dir / "critical_dims.json",
        "features/features_meta.json": feat_dir / "features_meta.json",
        "classifier/metrics.json": clf_dir / "metrics.json",
        "classifier/predictions.jsonl": clf_dir / "predictions.jsonl",
    }
    extra = {
        "force": bool(force),
        "seed": seed,
        "mitishift_enabled": bool(((cfg.get("mitishift_correction") or cfg.get("mitishift", {})) or {}).get("enabled", False)),
    }
    if mitishift is not None:
        extra["mitishift_dir"] = str(run_dir / "mitishift")
    _write_run_manifest(run_dir, cfg, artifacts=artifacts, extra=extra)

    return metrics
