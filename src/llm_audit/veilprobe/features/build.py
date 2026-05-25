# src/llm_audit/veilprobe/features/build.py
from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import math
import numpy as np

from llm_audit.utils.dataclasses import dataclass_from_dict
from llm_audit.utils.jsonl import read_jsonl, write_jsonl
from llm_audit.veilprobe.mapper.extract import MappingFeatureConfig, extract_mapping_features


@dataclass
class FeatureBuildConfig:
    """
    VeilProbe (IJCAI'25) paper-style feature construction.

    Paper feature:
      Z = concat(Zs, Zec)
        Zs  = avg_k Z_map(s, s_out_k)
        Zr  = avg_k Z_map(r, r_out_k)
        Zc  = Zs - Zr
        Zec = Zc with non-critical dims set to 0 (same dim D)
    """
    # extraction
    encode_batch_size: int = 16  # keep this name for YAML backward-compat
    max_src_len: int = 256
    max_tgt_len: int = 256
    representation: str = "full"  # full / full-lt / ll / llt
    max_suffixes: int = 3

    # selection
    ttest_alpha: float = 0.05
    min_effect: float = 0.0
    min_critical_dims: int = 1  # avoid empty mask
    # optional upper bound for selected critical dims; None or <=0 means "no cap"
    max_critical_dims: Optional[int] = None

    # NEW (mitishift support): explicit override of critical dims (takes precedence)
    # If provided and non-empty, build_features will NOT read GT / t-test.
    critical_idx_override: Optional[List[int]] = None


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _sha256_text(s: str) -> str:
    h = hashlib.sha256()
    h.update(s.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    # Stable hash for meta / reproducibility checks (sorted keys, no whitespace variance)
    try:
        s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        s = str(obj)
    return _sha256_text(s)


def _read_gt_ids(path: Path) -> Tuple[set, set]:
    d = json.loads(path.read_text(encoding="utf-8"))
    pos = set(map(str, d.get("pos_ids", [])))
    neg = set(map(str, d.get("neg_ids", [])))
    return pos, neg


def _first_k_suffixes(suffixes: Any, k: int) -> List[str]:
    if suffixes is None:
        return []
    if isinstance(suffixes, list):
        out: List[str] = []
        for x in suffixes:
            if x is None:
                continue
            out.append(str(x))
            if len(out) >= k:
                break
        return out
    return [str(suffixes)]


def _align_pairs_by_id(pairs_o: List[dict], pairs_r: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Align perturbed rows by id; keep original order."""
    r_by_id: Dict[str, dict] = {}
    for r in pairs_r:
        rid = r.get("id")
        if isinstance(rid, str) and rid not in r_by_id:
            r_by_id[rid] = r

    aligned_o: List[dict] = []
    aligned_r: List[dict] = []
    miss = 0
    for o in pairs_o:
        oid = o.get("id")
        if not isinstance(oid, str):
            continue
        rr = r_by_id.get(oid)
        if rr is None:
            miss += 1
            continue
        aligned_o.append(o)
        aligned_r.append(rr)

    if miss > 0:
        print(f"[build_features] warning: missing perturbed rows for {miss} ids; dropping them.")
    return aligned_o, aligned_r


def _mapping_feature_cfg(
    cfg: FeatureBuildConfig,
    mapper_dir: Path,
    device: Optional[str] = None,
) -> MappingFeatureConfig:
    """
    Build MappingFeatureConfig using the current MappingFeatureConfig API.

    Notes:
      - FeatureBuildConfig keeps 'encode_batch_size' for YAML backward-compat.
      - MappingFeatureConfig expects 'batch_size' and requires 'model_dir'.
      - device is stored in cfg.device and enforced in mapper/extract.py (no silent CPU fallback if cuda requested).
    """
    dev = str(device) if device is not None else "cuda"
    return MappingFeatureConfig(
        model_dir=str(mapper_dir),
        batch_size=int(cfg.encode_batch_size),
        max_src_len=int(cfg.max_src_len),
        max_tgt_len=int(cfg.max_tgt_len),
        device=dev,
        representation=str(cfg.representation),
    )


def _extract_avg_over_suffixes(
    texts: Sequence[str],
    suffixes_list: Sequence[List[str]],
    mapper_dir: Path,
    cfg: FeatureBuildConfig,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Extract mapping features for each (text, suffix) and average over suffixes for each text.
    """
    mcfg = _mapping_feature_cfg(cfg, mapper_dir=Path(mapper_dir), device=device)

    # Flatten pairs (text, suffix)
    flat_src: List[str] = []
    flat_tgt: List[str] = []
    flat_owner: List[int] = []  # index of original sample for each flat pair

    for i, (t, sufs) in enumerate(zip(texts, suffixes_list)):
        if not sufs:
            flat_src.append(t)
            flat_tgt.append("")
            flat_owner.append(i)
            continue
        for s in sufs:
            flat_src.append(t)
            flat_tgt.append(s)
            flat_owner.append(i)

    # NEW API: extract_mapping_features(src_texts, tgt_texts, cfg)
    Zflat = extract_mapping_features(
        src_texts=flat_src,
        tgt_texts=flat_tgt,
        cfg=mcfg,
    )
    Zflat = np.asarray(Zflat, dtype=np.float32)
    if Zflat.ndim != 2:
        raise ValueError(f"extract_mapping_features must return [N, D], got shape {Zflat.shape}")

    n = len(texts)
    D = int(Zflat.shape[1])
    Zsum = np.zeros((n, D), dtype=np.float32)
    Zcnt = np.zeros((n,), dtype=np.int64)

    for row, owner in enumerate(flat_owner):
        Zsum[owner] += Zflat[row]
        Zcnt[owner] += 1

    Zcnt = np.clip(Zcnt, 1, None)
    return (Zsum / Zcnt[:, None]).astype(np.float32)


def _welch_ttest_pvals_and_effect(Zp: np.ndarray, Zn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Welch's t-test (two-sided) p-values + effect (|mean diff|) for each dimension.

    This matches the VeilProbe baseline implementation:
      - Welch t-statistic with unequal variances
      - degrees-of-freedom via Welch-Satterthwaite
      - p-values computed with Student-t survival function when SciPy is available,
        otherwise a normal approximation fallback.

    Returns:
      (pvals, effect)
    """
    Zp = np.asarray(Zp, dtype=np.float64)
    Zn = np.asarray(Zn, dtype=np.float64)
    n1 = max(1, Zp.shape[0])
    n2 = max(1, Zn.shape[0])

    mu1 = np.nanmean(Zp, axis=0)
    mu2 = np.nanmean(Zn, axis=0)
    v1 = np.nanvar(Zp, axis=0, ddof=1) if n1 > 1 else np.nanvar(Zp, axis=0, ddof=0)
    v2 = np.nanvar(Zn, axis=0, ddof=1) if n2 > 1 else np.nanvar(Zn, axis=0, ddof=0)

    se2 = (v1 / n1) + (v2 / n2)
    se = np.sqrt(np.maximum(se2, 1e-12))
    t = (mu1 - mu2) / se

    num = se2**2
    den = (v1**2) / (n1**2 * max(n1 - 1, 1)) + (v2**2) / (n2**2 * max(n2 - 1, 1))
    df = np.where(den > 0, num / den, 1.0)
    df = np.clip(df, 1.0, 1e9)

    at = np.abs(t)

    try:
        from scipy.stats import t as student_t  # type: ignore

        p = 2.0 * student_t.sf(at, df)
        p = np.clip(p, 0.0, 1.0)
    except Exception:
        p = 2.0 * (1.0 - 0.5 * (1.0 + np.vectorize(math.erf)(at / np.sqrt(2.0))))
        p = np.clip(p, 0.0, 1.0)

    effect = np.abs(mu1 - mu2)
    return p.astype(np.float64), effect.astype(np.float64)


def _select_critical_dims(
    Zc: np.ndarray,
    idx_pos: np.ndarray,
    idx_neg: np.ndarray,
    alpha: float,
    min_effect: float,
    max_critical_dims: Optional[int] = None,
) -> List[int]:
    """Select critical dims using VeilProbe baseline rule.

    Rule:
      keep dim i if (p_i < alpha) AND (effect_i >= min_effect)
    Optional cap:
      if more than K dims pass, keep top-K ranked by:
        1) larger effect (descending)
        2) smaller p-value (ascending)
    """
    if idx_pos.size == 0 or idx_neg.size == 0:
        return []

    Zp = Zc[idx_pos]
    Zn = Zc[idx_neg]
    pvals, effect = _welch_ttest_pvals_and_effect(Zp, Zn)

    keep = (pvals < float(alpha)) & (effect >= float(min_effect))
    cand = np.where(keep)[0].astype(np.int64)
    if cand.size == 0:
        return []

    K: Optional[int] = None
    if max_critical_dims is not None:
        try:
            kk = int(max_critical_dims)
            if kk > 0:
                K = kk
        except Exception:
            K = None

    if K is not None and cand.size > K:
        eff = effect[cand]
        pv = pvals[cand]
        order = np.lexsort((pv, -eff))  # primary: -eff, secondary: pv
        cand = cand[order[:K]]

    return cand.astype(int).tolist()


def _load_critical_dims(path: Path) -> Optional[List[int]]:
    """Load critical dims from JSON. Accepts either list[int] or {'critical_idx': list[int]}."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if isinstance(obj, dict) and "critical_idx" in obj:
        obj = obj["critical_idx"]

    if isinstance(obj, list) and all(isinstance(x, int) for x in obj):
        out = list(map(int, obj))
        return out if len(out) > 0 else None

    return None


def _validate_critical_dims(
    critical_idx: List[int],
    dim: int,
    *,
    min_dims: int,
    strict: bool,
    context: str,
) -> List[int]:
    """Ensure indices are within [0, dim). Optionally strict (raise) on invalid / too few."""
    clean = [int(x) for x in critical_idx if 0 <= int(x) < int(dim)]
    if len(clean) != len(critical_idx):
        msg = (
            f"[build_features] warning: {context}: filtered {len(critical_idx) - len(clean)} "
            f"out-of-range critical dims (dim={dim})."
        )
        if strict:
            raise ValueError(msg)
        print(msg)

    if len(clean) < int(min_dims):
        msg = (
            f"[build_features] {context}: critical dims count {len(clean)} < min_critical_dims {min_dims}."
        )
        if strict:
            raise ValueError(msg)
        print(f"[build_features] warning: {msg}")

    # de-duplicate preserving order
    seen = set()
    dedup: List[int] = []
    for x in clean:
        if x in seen:
            continue
        seen.add(x)
        dedup.append(x)
    return dedup


def build_features(
    pairs_original_jsonl: Path,
    pairs_perturbed_jsonl: Path,
    mapper_dir: Path,
    out_features_jsonl: Path,
    cfg: Union[FeatureBuildConfig, Dict[str, Any]],
    device: Optional[str] = None,
    ground_truth_json: Optional[Path] = None,
    critical_dims_json: Optional[Path] = None,
    *,
    strict_reuse_critical_dims: bool = False,
) -> None:
    """
    Build VeilProbe features.

    MitiShift-safe modes:
      1) cfg.critical_idx_override: use explicit dims; does NOT read GT.
      2) critical_dims_json provided and valid: reuse dims; GT may be None.
         If strict_reuse_critical_dims=True, loading failure raises (no silent fallback).

    Baseline mode:
      - If no override and no reusable dims, requires ground_truth_json and computes dims via t-test.
    """
    if isinstance(cfg, dict):
        cfg = dataclass_from_dict(FeatureBuildConfig, cfg)

    # Ensure output directory exists (prevents FileNotFoundError when writing meta/jsonl)
    out_features_jsonl = Path(out_features_jsonl)
    out_features_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Use mapper/original if present. Paper-aligned: use the SAME mapper for Zs and Zr.
    mapper_dir_o = mapper_dir / "original" if (mapper_dir / "original").exists() else mapper_dir
    if not mapper_dir_o.exists():
        raise FileNotFoundError(f"mapper_dir does not exist: {mapper_dir_o}")

    pairs_o = read_jsonl(pairs_original_jsonl)
    pairs_r = read_jsonl(pairs_perturbed_jsonl)
    pairs_o, pairs_r = _align_pairs_by_id(pairs_o, pairs_r)

    ids = [str(x["id"]) for x in pairs_o]
    labels = np.array([int(x.get("label", 0)) for x in pairs_o], dtype=np.int64)

    s_texts = [str(x.get("text", "")) for x in pairs_o]
    r_texts = [str(x.get("perturbed_text", x.get("text", ""))) for x in pairs_r]

    k = int(cfg.max_suffixes)
    s_suffixes = [_first_k_suffixes(x.get("suffixes", []), k) for x in pairs_o]
    r_suffixes = [_first_k_suffixes(x.get("suffixes_perturbed", x.get("suffixes", [])), k) for x in pairs_r]

    # IMPORTANT: use mapper_dir_o (NOT mapper_dir root)
    Zs = _extract_avg_over_suffixes(s_texts, s_suffixes, mapper_dir_o, cfg, device=device)
    Zr = _extract_avg_over_suffixes(r_texts, r_suffixes, mapper_dir_o, cfg, device=device)

    if Zs.shape != Zr.shape:
        raise ValueError(f"Zs/Zr shape mismatch: {Zs.shape} vs {Zr.shape}")

    Zc = (Zs - Zr).astype(np.float32)
    D = int(Zc.shape[1])

    # Resolve cap & avoid conflict with min_critical_dims.
    Kcap: Optional[int] = None
    if cfg.max_critical_dims is not None:
        try:
            kk = int(cfg.max_critical_dims)
            if kk > 0:
                Kcap = kk
        except Exception:
            Kcap = None

    min_dims = int(cfg.min_critical_dims)
    if Kcap is not None and min_dims > Kcap:
        print(
            f"[build_features] warning: min_critical_dims ({min_dims}) > max_critical_dims ({Kcap}); "
            f"clamping min_critical_dims to {Kcap}."
        )
        min_dims = Kcap

    # -----------------------------
    # Critical dims resolution order:
    #   (A) cfg.critical_idx_override
    #   (B) critical_dims_json reuse
    #   (C) compute from GT (requires ground_truth_json)
    # -----------------------------
    critical_idx: List[int] = []
    critical_source = "unknown"

    # (A) override
    if cfg.critical_idx_override is not None and len(cfg.critical_idx_override) > 0:
        critical_idx = list(map(int, cfg.critical_idx_override))
        critical_idx = _validate_critical_dims(
            critical_idx, D, min_dims=min_dims, strict=True, context="override"
        )
        critical_source = "override"

    # (B) load reusable dims
    if critical_source == "unknown" and critical_dims_json is not None:
        p = Path(critical_dims_json)
        if p.exists():
            loaded = _load_critical_dims(p)
            if loaded is not None:
                critical_idx = _validate_critical_dims(
                    loaded, D, min_dims=min_dims, strict=strict_reuse_critical_dims, context="reuse"
                )
                if len(critical_idx) >= min_dims:
                    critical_source = "reuse"
            elif strict_reuse_critical_dims:
                raise ValueError(f"[build_features] strict reuse enabled but failed to load: {p}")
        elif strict_reuse_critical_dims:
            raise FileNotFoundError(f"[build_features] strict reuse enabled but missing: {p}")

    # (C) compute from GT if still unresolved
    if critical_source == "unknown":
        if ground_truth_json is None:
            raise ValueError(
                "ground_truth_json is required unless you provide cfg.critical_idx_override or "
                "a valid critical_dims_json (or strict reuse mode)."
            )

        pos_ids, neg_ids = _read_gt_ids(ground_truth_json)
        idx_pos = np.array([i for i, _id in enumerate(ids) if _id in pos_ids], dtype=np.int64)
        idx_neg = np.array([i for i, _id in enumerate(ids) if _id in neg_ids], dtype=np.int64)

        critical_idx = _select_critical_dims(
            Zc=Zc,
            idx_pos=idx_pos,
            idx_neg=idx_neg,
            alpha=float(cfg.ttest_alpha),
            min_effect=float(cfg.min_effect),
            max_critical_dims=Kcap,
        )

        if len(critical_idx) < min_dims:
            # stable fallback: pick top-|mean diff| dims
            if idx_pos.size > 0 and idx_neg.size > 0:
                diff = np.abs(np.mean(Zc[idx_pos], axis=0) - np.mean(Zc[idx_neg], axis=0))
                topk = int(min_dims)
                if Kcap is not None:
                    topk = min(topk, Kcap)
                critical_idx = np.argsort(-diff)[:topk].astype(int).tolist()
            else:
                critical_idx = [0]

        # Final safety: enforce upper bound if any (e.g., after fallback)
        if Kcap is not None and len(critical_idx) > Kcap:
            if idx_pos.size > 0 and idx_neg.size > 0:
                diff = np.abs(np.mean(Zc[idx_pos], axis=0) - np.mean(Zc[idx_neg], axis=0))
                order = np.argsort(-diff[np.array(critical_idx, dtype=np.int64)])
                critical_idx = np.array(critical_idx, dtype=np.int64)[order[:Kcap]].astype(int).tolist()
            else:
                critical_idx = critical_idx[:Kcap]

        critical_idx = _validate_critical_dims(
            critical_idx, D, min_dims=min_dims, strict=True, context="gt_ttest"
        )
        critical_source = "gt_ttest"

        # Persist for reuse (default path for downstream).
        out_cd = out_features_jsonl.parent / "critical_dims.json"
        try:
            out_cd.write_text(json.dumps({"critical_idx": critical_idx}, indent=2), encoding="utf-8")
        except Exception:
            pass

        # If an explicit path was provided, also write there (best effort).
        if critical_dims_json is not None:
            try:
                Path(critical_dims_json).parent.mkdir(parents=True, exist_ok=True)
                Path(critical_dims_json).write_text(
                    json.dumps({"critical_idx": critical_idx}, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

    # If strict reuse is enabled, we MUST not silently pass with too few dims.
    if strict_reuse_critical_dims and len(critical_idx) < min_dims:
        raise ValueError(
            f"[build_features] strict reuse enabled but critical dims too few: "
            f"{len(critical_idx)} < {min_dims}"
        )

    # Construct mask & features
    mask = np.zeros((D,), dtype=np.float32)
    if len(critical_idx) > 0:
        mask[np.array(critical_idx, dtype=np.int64)] = 1.0

    Zec = (Zc * mask[None, :]).astype(np.float32)
    Z = np.concatenate([Zs, Zec], axis=1).astype(np.float32)

    meta = {
        "mapping_dir_used": str(mapper_dir_o),
        "mapping_dim": int(Zs.shape[1]),
        "feature_dim": int(Z.shape[1]),
        "zc_dim_selected": int(mask.sum()),
        "critical_idx_source": str(critical_source),
        "critical_idx": list(map(int, critical_idx)),
        "ttest_alpha": float(cfg.ttest_alpha),
        "min_effect": float(cfg.min_effect),
        "min_critical_dims": int(cfg.min_critical_dims),
        "max_critical_dims": (int(cfg.max_critical_dims) if cfg.max_critical_dims is not None else None),
        "max_suffixes": int(cfg.max_suffixes),
        "encode_batch_size": int(cfg.encode_batch_size),
        "pairs_original_jsonl": str(pairs_original_jsonl),
        "pairs_perturbed_jsonl": str(pairs_perturbed_jsonl),
        "pairs_original_sha256": _sha256_path(pairs_original_jsonl),
        "pairs_perturbed_sha256": _sha256_path(pairs_perturbed_jsonl),
        "ids_sha256": _sha256_json(ids),
        "strict_reuse_critical_dims": bool(strict_reuse_critical_dims),
        "critical_dims_json_used": (str(critical_dims_json) if critical_dims_json is not None else None),
        "critical_dims_json_sha256": (
            _sha256_path(Path(critical_dims_json))
            if critical_dims_json is not None and Path(critical_dims_json).exists()
            else None
        ),
        "critical_idx_sha256": _sha256_json(critical_idx),
    }
    (out_features_jsonl.parent / "features_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    rows = [{"id": ids[i], "label": int(labels[i]), "z": Z[i].astype(float).tolist()} for i in range(len(ids))]
    write_jsonl(out_features_jsonl, rows)
