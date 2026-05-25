from __future__ import annotations

import gc
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from llm_audit.dpdllm.features import build_dpdllm_features
from llm_audit.llm_clients.base import GenerationConfig
from llm_audit.llm_clients.factory import create_target_client
from llm_audit.utils.jsonl import append_jsonl, read_jsonl, write_jsonl
from llm_audit.utils.seed import set_seed
from llm_audit.veilprobe.classifier.train import train_protonet, score_features_with_saved_protonet
from mitishift.correction.weighted_svd import (
    bounded_linear_correction,
    build_score_weighted_shift_matrix,
    load_score_map,
    svd_shared_shift_basis,
)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_features(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    ids, y, rows = [], [], []
    for r in read_jsonl(path):
        ids.append(str(r["id"]))
        y.append(int(r.get("label", 0)))
        rows.append(np.asarray(r["z"], dtype=np.float64))
    if not rows:
        raise ValueError(f"No features found: {path}")
    return ids, np.asarray(y, dtype=np.int64), np.stack(rows, axis=0).astype(np.float64)


def _write_features(path: Path, ids: Sequence[str], y: np.ndarray, X: np.ndarray) -> None:
    rows = []
    for i, lab, z in zip(ids, y, X):
        rows.append({"id": str(i), "label": int(lab), "z": np.asarray(z, dtype=float).tolist()})
    write_jsonl(path, rows)


def _load_feature_map(path: Path) -> Dict[str, np.ndarray]:
    ids, _, X = _read_features(path)
    return {i: X[k] for k, i in enumerate(ids)}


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
        _cuda_cleanup()


def _paired_seed(*, base_seed: int, sample_id: str, salt: str) -> int:
    msg = f"{salt}|dpdllm_generation|{int(base_seed)}|{sample_id}".encode("utf-8")
    h = hashlib.sha256(msg).digest()
    seed = int.from_bytes(h[:8], "little", signed=False) % (2**31 - 1)
    return int(seed) if seed > 0 else 1


def _safe_generate_batch(
    target: Any,
    prompts: List[str],
    gen_cfg: GenerationConfig,
    *,
    use_batch: bool,
    ids: Optional[List[str]] = None,
    base_seed: int = 42,
    salt: str = "dpdllm_v1",
    paired_rng: bool = True,
) -> List[List[str]]:
    if not prompts:
        return []
    try:
        if paired_rng and ids is not None:
            seeds = [_paired_seed(base_seed=base_seed, sample_id=str(i), salt=salt) for i in ids]
            if use_batch and hasattr(target, "generate_batch"):
                try:
                    out = target.generate_batch(prompts, gen_cfg, per_sample_seeds=seeds)  # type: ignore[attr-defined]
                except TypeError:
                    out = []
                    for seed, p in zip(seeds, prompts):
                        set_seed(int(seed))
                        out.append(list(target.generate(p, gen_cfg)))
            else:
                out = []
                for seed, p in zip(seeds, prompts):
                    set_seed(int(seed))
                    out.append(list(target.generate(p, gen_cfg)))
        elif use_batch:
            out = target.generate_batch(prompts, gen_cfg)  # type: ignore[attr-defined]
        else:
            out = [target.generate(p, gen_cfg) for p in prompts]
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
        return _safe_generate_batch(target, prompts[:mid], gen_cfg, use_batch=use_batch, ids=ids[:mid] if ids else None, base_seed=base_seed, salt=salt, paired_rng=paired_rng) + _safe_generate_batch(
            target, prompts[mid:], gen_cfg, use_batch=use_batch, ids=ids[mid:] if ids else None, base_seed=base_seed, salt=salt, paired_rng=paired_rng
        )


def _existing_ids(path: Path) -> set[str]:
    ids = set()
    if not path.exists():
        return ids
    for r in read_jsonl(path):
        if r.get("id") is not None:
            ids.add(str(r["id"]))
    return ids


def _batched(xs: List[Any], bs: int):
    bs = max(1, int(bs))
    for i in range(0, len(xs), bs):
        yield xs[i : i + bs]


def _apply_view(text: str, prefix: str, template: str = "") -> str:
    prefix = str(prefix or "")
    template = str(template or "")
    if template:
        if "{text}" not in template:
            raise ValueError("mitishift.calibration.prompt_template must contain {text}")
        return template.format(text=text, prefix=prefix)
    return prefix + text


def generate_view_pairs(
    *,
    target: Any,
    input_texts_jsonl: Path,
    out_pairs_jsonl: Path,
    ids: Sequence[str],
    view_name: str,
    prefix: str,
    cfg: Mapping[str, Any],
    seed: int = 42,
    force: bool = False,
) -> None:
    out_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if force and out_pairs_jsonl.exists():
        out_pairs_jsonl.unlink()
    wanted = {str(x) for x in ids}
    done = set() if force else _existing_ids(out_pairs_jsonl)
    rows = []
    for r in read_jsonl(input_texts_jsonl):
        rid = str(r.get("id"))
        if rid not in wanted or rid in done:
            continue
        text = str(r.get("prefix", r.get("text", "")) or "")
        raw_text = str(r.get("raw_text", r.get("full_text", text)) or text)
        postscript = str(r.get("postscript", "") or "")
        full_text = str(r.get("full_text", raw_text) or raw_text)
        prompt = _apply_view(text, prefix, str(cfg.get("prompt_template", "") or ""))
        rows.append((rid, int(r.get("label", 0)), text, raw_text, prompt, postscript, full_text))

    gen_cfg = GenerationConfig(
        max_new_tokens=int(cfg.get("max_new_tokens", 128)),
        n_suffixes=int(cfg.get("n_suffixes", cfg.get("n", 1))),
        temperature=float(cfg.get("temperature", 0.0)),
        top_p=float(cfg.get("top_p", 1.0)),
    )
    use_batch = hasattr(target, "generate_batch")
    bs = int(cfg.get("batch_size", 1) or 1)
    pbar = tqdm(total=len(rows), desc=f"calib-{view_name}")
    for chunk in _batched(rows, bs):
        prompts = [x[4] for x in chunk]
        ids_chunk = [x[0] for x in chunk]
        outs = _safe_generate_batch(
            target,
            prompts,
            gen_cfg,
            use_batch=bool(use_batch),
            ids=ids_chunk,
            base_seed=int(seed),
            salt=str(cfg.get("paired_rng_salt", "dpdllm_v1")),
            paired_rng=bool(cfg.get("paired_rng", True)),
        )
        out_rows = []
        for (rid, label, text, raw_text, prompt, postscript, full_text), suffixes in zip(chunk, outs):
            out_rows.append(
                {
                    "id": rid,
                    "label": int(label),
                    "text": prompt,
                    "raw_text": raw_text,
                    "full_text": full_text,
                    "base_text": text,
                    "prefix_text": text,
                    "postscript": postscript,
                    "view": str(view_name),
                    "prefix": str(prefix),
                    "suffixes": suffixes,
                    "dpdllm_protocol": "prefix_to_generated_postscript_view_calibration",
                    "paired_rng": bool(cfg.get("paired_rng", True)),
                    "paired_rng_salt": str(cfg.get("paired_rng_salt", "dpdllm_v1")) if bool(cfg.get("paired_rng", True)) else None,
                }
            )
        append_jsonl(out_pairs_jsonl, out_rows)
        pbar.update(len(chunk))
    pbar.close()


def _choose_trainneg_ids(
    *,
    baseline_features_jsonl: Path,
    ground_truth_json: Path,
    n: int,
    seed: int,
) -> List[str]:
    ids, y, _ = _read_features(baseline_features_jsonl)
    gt = _read_json(ground_truth_json, default={})
    excluded = {str(x) for x in (gt.get("pos_ids", []) + gt.get("neg_ids", []))}
    cand = [i for i, lab in zip(ids, y) if int(lab) == 0 and i not in excluded]
    rnd = random.Random(int(seed))
    rnd.shuffle(cand)
    return cand[: min(int(n), len(cand))]



def _apply_projection(X: np.ndarray, M: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) @ M.T + b[None, :]).astype(np.float32)


def maybe_run_dpdllm_mitishift(
    *,
    run_cfg: Dict[str, Any],
    run_dir: Path,
    input_texts_jsonl: Path,
    gt_json: Path,
    baseline_features_jsonl: Path,
) -> Optional[Dict[str, Any]]:
    mitishift_cfg = dict((run_cfg.get("mitishift_correction") or run_cfg.get("mitishift", {})) or {})
    if not bool(mitishift_cfg.get("enabled", False)):
        return None

    mitishift_dir = run_dir / "mitishift"
    calib_dir = mitishift_dir / "calibration"
    mitishift_dir.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    _write_json(mitishift_dir / "mitishift_config_resolved.json", mitishift_cfg)

    seed = int((run_cfg.get("run", {}) or {}).get("seed", 42))
    views = list(mitishift_cfg.get("views", []) or [])
    if not views:
        raise ValueError("MitiShift is enabled but no selected probing views are provided")

    trainneg_path = calib_dir / "trainneg_ids.json"
    if trainneg_path.exists() and not bool(mitishift_cfg.get("force_recalibrate", False)):
        trainneg_ids = [str(x) for x in _read_json(trainneg_path)]
    else:
        trainneg_ids = _choose_trainneg_ids(
            baseline_features_jsonl=baseline_features_jsonl,
            ground_truth_json=gt_json,
            n=int(mitishift_cfg.get("calibration_size", 450)),
            seed=seed,
        )
        _write_json(trainneg_path, trainneg_ids)

    # 1) Generate calibration outputs for each selected view.
    target = create_target_client(run_cfg)
    feature_cfg = dict((run_cfg.get("dpdllm", {}) or {}).get("features", {}) or {})
    cal_sampling = dict(mitishift_cfg.get("calibration_sampling", {}) or (run_cfg.get("sampling", {}) or {}))
    force_cal = bool(mitishift_cfg.get("force_recalibrate", False))
    view_manifest = []
    try:
        for v in views:
            name = str(v.get("name"))
            prefix = str(v.get("prefix", ""))
            if not name:
                raise ValueError(f"Invalid MitiShift probing view without name: {v}")
            vdir = calib_dir / name
            pairs = vdir / "pairs.jsonl"
            feats = vdir / "features" / "features.jsonl"
            generate_view_pairs(
                target=target,
                input_texts_jsonl=input_texts_jsonl,
                out_pairs_jsonl=pairs,
                ids=trainneg_ids,
                view_name=name,
                prefix=prefix,
                cfg=cal_sampling,
                seed=seed,
                force=force_cal,
            )
            build_dpdllm_features(pairs_jsonl=pairs, out_features_jsonl=feats, cfg=feature_cfg, force=force_cal)
            view_manifest.append({"name": name, "prefix": prefix, "pairs": str(pairs), "features": str(feats)})
    finally:
        _release_target_client(target)

    _write_json(
        calib_dir / "manifest.json",
        {
            "type": "mitishift_calibration",
            "views": view_manifest,
            "trainneg_ids": str(trainneg_path),
            "trainneg_only": True,
            "forbid_gt_in_calibration": True,
            "test_time_multiview": False,
            "uses_eval_metric_for_selection": False,
            "uses_target_logits": False,
        },
    )

    # 2) Fit MitiShift score-weighted shared-shift correction.
    base_map = _load_feature_map(baseline_features_jsonl)
    common_ids = [i for i in trainneg_ids if i in base_map]
    if not common_ids:
        raise ValueError("No known non-training calibration ids found in baseline features")

    score_dir = calib_dir / "scores"
    baseline_scores_path = score_dir / "original.jsonl"
    score_features_with_saved_protonet(
        reference_features_jsonl=baseline_features_jsonl,
        target_features_jsonl=baseline_features_jsonl,
        ground_truth_json=gt_json,
        classifier_dir=run_dir / "classifier",
        cfg=run_cfg.get("classifier", {}) or {},
        output_jsonl=baseline_scores_path,
        ids_filter=set(common_ids),
    )
    baseline_scores = load_score_map(baseline_scores_path)

    view_feature_maps: Dict[str, Dict[str, np.ndarray]] = {}
    view_scores: Dict[str, Dict[str, float]] = {}
    view_score_files: Dict[str, str] = {}
    for vm in view_manifest:
        vname = str(vm["name"])
        fpath = Path(vm["features"])
        score_path = score_dir / f"{vname}.jsonl"
        score_features_with_saved_protonet(
            reference_features_jsonl=baseline_features_jsonl,
            target_features_jsonl=fpath,
            ground_truth_json=gt_json,
            classifier_dir=run_dir / "classifier",
            cfg=run_cfg.get("classifier", {}) or {},
            output_jsonl=score_path,
            ids_filter=set(common_ids),
        )
        view_feature_maps[vname] = _load_feature_map(fpath)
        view_scores[vname] = load_score_map(score_path)
        view_score_files[vname] = str(score_path)

    S, shift_meta = build_score_weighted_shift_matrix(
        ids=common_ids,
        baseline_features=base_map,
        view_features=view_feature_maps,
        baseline_scores=baseline_scores,
        view_scores=view_scores,
    )
    shift_meta["baseline_scores"] = str(baseline_scores_path)
    shift_meta["view_scores"] = view_score_files
    shift_meta["selected_views"] = [{"name": v["name"], "prefix": v["prefix"]} for v in view_manifest]
    _write_json(mitishift_dir / "fpp_by_view.json", {"views": shift_meta.get("views", []), "selected_views": shift_meta["selected_views"]})
    _write_json(mitishift_dir / "selected_views.json", {"selected_views": shift_meta["selected_views"]})
    _write_json(mitishift_dir / "shift_matrix_meta.json", shift_meta)
    np.savez_compressed(mitishift_dir / "shift_sample_matrix.npz", S=S.astype(np.float32))

    feature_dim = int(next(iter(base_map.values())).shape[0])
    rank_cap = int(mitishift_cfg.get("shared_k", mitishift_cfg.get("shared_k_max", 16)))
    U, basis_meta = svd_shared_shift_basis(
        S,
        energy_tau=float(mitishift_cfg.get("tau", mitishift_cfg.get("energy_tau", 0.95))),
        rank_cap=rank_cap,
        min_rank=1,
    )
    pass_gate = bool(S.shape[0] > 0 and U.shape[1] > 0)
    requested_alpha = float(mitishift_cfg.get("alpha", mitishift_cfg.get("strength", 0.9)))
    alpha = requested_alpha if pass_gate else 0.0
    M = bounded_linear_correction(U, strength=alpha)
    b = np.zeros((feature_dim,), dtype=np.float64)

    np.savez(
        mitishift_dir / "P_final.npz",
        M=M.astype(np.float64),
        b=b.astype(np.float64),
        U_shared=U.astype(np.float64),
        fit_dim=np.asarray([feature_dim], dtype=np.int64),
        feature_dim=np.asarray([feature_dim], dtype=np.int64),
        apply_only_zs=np.asarray([0], dtype=np.int64),
        alpha=np.asarray([alpha], dtype=np.float64),
    )
    fit_metrics = {
        "type": "mitishift_score_weighted_svd_correction",
        "shift_matrix": {
            "path": str(mitishift_dir / "shift_sample_matrix.npz"),
            "meta_path": str(mitishift_dir / "shift_matrix_meta.json"),
            "n_rows": int(S.shape[0]),
            "fit_dim": int(feature_dim),
            "definition": shift_meta.get("definition"),
        },
        "fpp": {"path": str(mitishift_dir / "fpp_by_view.json"), "views": shift_meta.get("views", [])},
        "shared_shift_basis": basis_meta,
        "correction": {
            "formula": "M = I - lambda * B B^T",
            "strength_lambda_requested": float(requested_alpha),
            "strength_lambda_applied": float(alpha),
            "matrix_path": str(mitishift_dir / "P_final.npz"),
            "proj_strength_fro": float(np.linalg.norm(np.eye(feature_dim) - M) / max(1, feature_dim)),
            "b_norm": float(np.linalg.norm(b)),
        },
    }
    gate_metrics = {
        "type": "mitishift_minimal_safety_gate",
        "alpha": float(alpha),
        "gate_pass": bool(pass_gate),
        "reason": "ok" if pass_gate else "no_positive_score_weighted_shift",
        "n_shift_rows": int(S.shape[0]),
        "basis_rank": int(U.shape[1]),
    }
    _write_json(mitishift_dir / "fit_metrics.json", fit_metrics)
    _write_json(mitishift_dir / "gate_metrics.json", gate_metrics)

    if bool(mitishift_cfg.get("calibration_only", False)):
        return {
            "enabled": True,
            "calibration_only": True,
            "gate_pass": bool(pass_gate),
            "alpha": float(alpha),
            "selected_views": [v["name"] for v in view_manifest],
            "fit_metrics": fit_metrics,
            "gate_metrics": gate_metrics,
            "message": "Calibration completed; correction was not applied because calibration_only=true.",
        }

    # 3) Apply correction to all baseline features and re-run same ProtoNet protocol.
    ids, y, X = _read_features(baseline_features_jsonl)
    Xd = _apply_projection(X, M, b)
    corrected_features = mitishift_dir / "features_corrected.jsonl"
    _write_features(corrected_features, ids, y, Xd)
    clf_cfg = run_cfg.get("classifier", {}) or {}
    metrics_corrected = train_protonet(
        features_jsonl=corrected_features,
        out_dir=mitishift_dir / "classifier",
        cfg=clf_cfg,
        ground_truth_json=gt_json,
        force=True,
    )
    _write_json(mitishift_dir / "metrics_corrected.json", metrics_corrected)

    return {
        "enabled": True,
        "metrics_corrected": metrics_corrected,
        "gate_pass": bool(pass_gate),
        "alpha": float(alpha),
        "selected_views": [v["name"] for v in view_manifest],
        "features_corrected": str(corrected_features),
        "fit_metrics": fit_metrics,
        "gate_metrics": gate_metrics,
    }
