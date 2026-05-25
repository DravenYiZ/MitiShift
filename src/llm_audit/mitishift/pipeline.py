from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Optional torch (for cuda cleanup)
try:
    import torch
except Exception:  # pragma: no cover
    torch = None

# Progress bars (optional)
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(it, **kwargs):
        return it

from llm_audit.llm_clients.base import GenerationConfig
from llm_audit.llm_clients.factory import create_target_client
from llm_audit.utils.seed import set_seed
from llm_audit.utils.jsonl import read_jsonl
from llm_audit.veilprobe.classifier.train import train_protonet, score_features_with_saved_protonet
from llm_audit.veilprobe.features.build import build_features

from .env_views import EnvView, generate_pairs_for_env, generate_pairs_perturbed_for_env
from mitishift.correction.weighted_svd import (
    bounded_linear_correction,
    build_score_weighted_shift_matrix,
    load_score_map,
    svd_shared_shift_basis,
    write_json as write_json_simple,
)


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    return dict(np.load(path, allow_pickle=False))


@dataclass
class CorrectionGateConfig:
    # Lightweight safety gate for correction. The paper path uses FPP-positive
    # score-weighted rows and the bounded linear correction.
    p0: float = 0.05
    t_min: float = 0.0
    B: int = 200
    stat_seed: int = 123
    adaptive_tmin: bool = True
    rho_min: float = 0.05
    kappa_min_ratio: float = 0.5
    require_score_check: bool = False
    p_score_check_min: float = 0.20
    require_score_check_improve: bool = False
    eps: float = 1e-12
    ridge: float = 0.0
    shrinkage: float = 0.0


@dataclass
class MitiShiftConfig:
    enabled: bool = False

    # calibration
    n_calib: int = 450
    seed: int = 123

    # Paired RNG during calibration generation (per-sample id seeding across env views)
    # Helps ensure gate/fit learn shift instead of sampling noise.
    paired_rng: bool = False
    paired_rng_salt: str = "mitishift_paired_rng_v1"
    views: List[Dict[str, str]] = field(default_factory=list)
    reuse_baseline_perturbations: bool = True

    # Score-weighted SVD basis selection.
    tau: float = 0.95

    # Shared shift basis selection (explicit; do not rely on env vars)
    # - mode: 'tau' (threshold), 'energy' (cumulative energy fraction), 'topk' (fixed k)
    shared_basis_mode: str = "tau"
    # For energy mode: target cumulative energy fraction in (0,1]. If None, defaults to `tau`.
    shared_energy_eta: Optional[float] = None
    # Cap the number of shared shift directions (prevents over-erasure)
    shared_k_max: int = 16
    # Optional floor on eigenvalues when selecting shared directions
    shared_tau_floor: float = 0.0

    # bounded linear correction
    eps: float = 1e-12

        # Safety / correctness
    # - strict_reuse_critical_dims: MitiShift calibration MUST reuse baseline mask. If missing/bad -> fail.
    # - forbid_gt_in_calibration: MitiShift calibration must never read GT (prevents hidden leakage).
    strict_reuse_critical_dims: bool = True
    forbid_gt_in_calibration: bool = True

    # Result optimization
    # Apply mitishift only to Zs (mapper feature) and keep Zec unchanged to reduce harm.
    apply_only_zs: bool = True

    # Continuous strength knob in [0,1].
    # 0.0 => No-Op; 1.0 => full mitishift; intermediate => partial mitishift.
    strength: float = 0.9

    # gate
    gate: CorrectionGateConfig = field(default_factory=CorrectionGateConfig)

    # execution
    max_batch: int = 8
    calibration_only: bool = False
    force_recalibrate: bool = False
    force_apply: bool = False

    # GPU enforcement
    require_cuda: bool = False
    mapper_device: Optional[str] = None


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fingerprint_file(path: Path, prefix_bytes: int = 1_048_576) -> Dict[str, Any]:
    """Return a lightweight but stable fingerprint for large artifacts.

    We avoid hashing entire potentially huge JSONL files; instead hash the first
    prefix_bytes and include size/mtime. This is sufficient to catch common
    resume/mixing mistakes.
    """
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


def _fingerprint_compatible(old_fp: Dict[str, Any], new_fp: Dict[str, Any]) -> bool:
    """Compare fingerprints ignoring mtime.
    We require same size and same sha256_prefix (for the same prefix_bytes).
    """
    if not old_fp.get("exists", False) or not new_fp.get("exists", False):
        return False
    if int(old_fp.get("size", -1)) != int(new_fp.get("size", -2)):
        return False
    if str(old_fp.get("sha256_prefix", "")) != str(new_fp.get("sha256_prefix", "")):
        return False
    if int(old_fp.get("sha256_prefix_bytes", 0)) != int(new_fp.get("sha256_prefix_bytes", 0)):
        return False
    return True


def _assert_manifest_compatible(
    *,
    manifest_path: Path,
    expected: Dict[str, Any],
    allow_upgrade: bool = True,
) -> Dict[str, Any]:
    """Fail-fast against cache mixing / ID drift.

    If manifest exists, verify key fields match `expected`.
    If compatible and allow_upgrade, merge missing keys from expected and rewrite.
    Returns the loaded (possibly upgraded) manifest.
    """
    if not manifest_path.exists():
        return expected

    old = _read_json(manifest_path)
    mism: List[str] = []

    # scalar fields
    for k in ["seed", "n_calib", "paired_rng", "paired_rng_salt", "apply_only_zs", "forbid_gt_in_calibration", "strict_reuse_critical_dims"]:
        if str(old.get(k, None)) != str(expected.get(k, None)):
            mism.append(f"{k}: {old.get(k)} != {expected.get(k)}")

    # dims
    od = (old.get("dims", {}) or {})
    nd = (expected.get("dims", {}) or {})
    for k in ["zs_dim", "feature_dim", "fit_dim"]:
        if str(od.get(k, None)) != str(nd.get(k, None)):
            mism.append(f"dims.{k}: {od.get(k)} != {nd.get(k)}")

    # basis/correction/gate configs (load-bearing)
    for block in ["shift_basis", "bounded_correction", "gate"]:
        ob = (old.get(block, {}) or {})
        nb = (expected.get(block, {}) or {})
        # only compare keys present in expected (so we can upgrade old manifests)
        for k, v in nb.items():
            if str(ob.get(k, None)) != str(v):
                mism.append(f"{block}.{k}: {ob.get(k)} != {v}")

    # env vars that affect algorithmic behavior
    oe = (old.get("env", {}) or {})
    ne = (expected.get("env", {}) or {})
    for k, v in ne.items():
        if k in oe and str(oe.get(k)) != str(v):
            mism.append(f"env.{k}: {oe.get(k)} != {v}")

    # gen config + views
    if json.dumps(old.get("gen_cfg", {}), sort_keys=True) != json.dumps(expected.get("gen_cfg", {}), sort_keys=True):
        mism.append("gen_cfg mismatch")
    if json.dumps(old.get("views", []), sort_keys=True) != json.dumps(expected.get("views", []), sort_keys=True):
        mism.append("views mismatch")

    # baseline critical dims
    oc = (old.get("baseline_critical_dims", {}) or {})
    nc = (expected.get("baseline_critical_dims", {}) or {})
    if json.dumps(oc.get("critical_idx", []), sort_keys=True) != json.dumps(nc.get("critical_idx", []), sort_keys=True):
        mism.append("baseline critical_idx mismatch")

    # fingerprints for primary inputs (ignore mtime)
    oi = (old.get("inputs", {}) or {})
    ni = (expected.get("inputs", {}) or {})
    for k in ["input_texts", "gt_json", "baseline_pairs_perturbed", "baseline_features"]:
        if k in oi and k in ni:
            if not _fingerprint_compatible(oi[k], ni[k]):
                mism.append(f"input fingerprint mismatch: {k}")

    if mism:
        raise RuntimeError(
            "[mitishift] calibration manifest mismatch (likely mixed cache / changed config).\n"
            + "\n".join("  - " + m for m in mism[:25])
            + "\nFix: set mitishift.force_recalibrate=true OR delete the run's mitishift/calibration folder."
        )

    if allow_upgrade:
        merged = dict(old)
        # deep-merge a few known blocks
        for k in ["shift_basis", "bounded_correction", "gate", "env", "dims", "inputs"]:
            mb = dict((merged.get(k, {}) or {}))
            mb.update((expected.get(k, {}) or {}))
            merged[k] = mb
        for k in ["views", "gen_cfg", "baseline_critical_dims"]:
            merged[k] = expected.get(k, merged.get(k))
        for k in ["seed", "n_calib", "paired_rng", "paired_rng_salt", "apply_only_zs", "forbid_gt_in_calibration", "strict_reuse_critical_dims"]:
            merged[k] = expected.get(k, merged.get(k))
        try:
            write_json_simple(manifest_path, merged)
        except Exception:
            pass
        return merged

    return old

def _read_features_meta(features_jsonl: Path) -> Dict[str, Any]:
    meta = features_jsonl.parent / "features_meta.json"
    if not meta.exists():
        raise FileNotFoundError(f"Missing features_meta.json next to features: {meta}")
    return _read_json(meta)


def _get_mapping_dim_and_feature_dim(baseline_features_jsonl: Path) -> Tuple[int, int]:
    meta = _read_features_meta(baseline_features_jsonl)
    if "mapping_dim" not in meta or "feature_dim" not in meta:
        raise ValueError(f"features_meta.json missing mapping_dim/feature_dim: {baseline_features_jsonl.parent}")
    return int(meta["mapping_dim"]), int(meta["feature_dim"])


def _assert_jsonl_ids(
    jsonl_path: Path,
    *,
    allowed_ids: Sequence[str],
    min_count: Optional[int] = None,
    context: str = "",
) -> None:
    """Fail-fast check for resume/mixing bugs.

    Ensures:
      - all ids in jsonl_path are within allowed_ids
      - optionally, the number of unique ids is at least min_count
    """
    allowed = set(map(str, allowed_ids))
    seen: set[str] = set()
    extra: set[str] = set()
    for r in read_jsonl(jsonl_path):
        if "id" not in r:
            continue
        _id = str(r["id"])
        seen.add(_id)
        if _id not in allowed:
            extra.add(_id)
            if len(extra) >= 8:
                break
    if extra:
        raise ValueError(
            f"[mitishift] {context} contains ids outside TrainNeg calibration set. "
            f"path={jsonl_path} extra={sorted(list(extra))[:8]}"
        )
    if min_count is not None and len(seen) < int(min_count):
        raise ValueError(
            f"[mitishift] {context} has too few unique ids: {len(seen)} < {int(min_count)}. path={jsonl_path}"
        )


def _as_mitishift_cfg(obj: Optional[Dict[str, Any]]) -> MitiShiftConfig:
    if not obj:
        return MitiShiftConfig(enabled=False)
    cfg = MitiShiftConfig()

    # Backward/alternate key aliases (accept older YAML field names)
    if "svd_r" in obj and "r" not in obj:
        obj["r"] = obj["svd_r"]
    if "correction_eps" in obj and "eps" not in obj:
        obj["eps"] = obj["correction_eps"]

    # Support gate config provided as {stat_gate, geometry_gate, structure_gate} blocks.
    if "gate" not in obj:
        gate = {}
        gate.update(obj.get("stat_gate", {}) or {})
        gate.update(obj.get("geometry_gate", {}) or {})
        gate.update(obj.get("structure_gate", {}) or {})
        if gate:
            obj["gate"] = gate

    cfg.enabled = bool(obj.get("enabled", True))
    cfg.n_calib = int(obj.get("n_calib", cfg.n_calib))
    cfg.seed = int(obj.get("seed", cfg.seed))
    # Paired RNG (optional)
    cfg.paired_rng = bool(obj.get("paired_rng", obj.get("paired_rng_enabled", cfg.paired_rng)))
    pr_salt = obj.get("paired_rng_salt", cfg.paired_rng_salt)
    cfg.paired_rng_salt = str(pr_salt)
    cfg.views = list(obj.get("views", cfg.views))
    cfg.reuse_baseline_perturbations = bool(obj.get("reuse_baseline_perturbations", cfg.reuse_baseline_perturbations))
    cfg.tau = float(obj.get("tau", cfg.tau))
    cfg.eps = float(obj.get("eps", cfg.eps))
    cfg.strict_reuse_critical_dims = bool(obj.get("strict_reuse_critical_dims", cfg.strict_reuse_critical_dims))
    cfg.forbid_gt_in_calibration = bool(obj.get("forbid_gt_in_calibration", cfg.forbid_gt_in_calibration))
    cfg.apply_only_zs = bool(obj.get("apply_only_zs", cfg.apply_only_zs))
    # Shared shift basis selection (explicit)
    sbm = obj.get("shared_basis_mode", cfg.shared_basis_mode)
    cfg.shared_basis_mode = str(sbm).strip().lower()
    se = obj.get("shared_energy_eta", cfg.shared_energy_eta)
    cfg.shared_energy_eta = (None if se is None else float(se))
    cfg.shared_k_max = int(obj.get("shared_k_max", cfg.shared_k_max))
    cfg.shared_tau_floor = float(obj.get("shared_tau_floor", cfg.shared_tau_floor))
    # Continuous strength scaling
    cfg.strength = float(obj.get("strength", cfg.strength))
    cfg.max_batch = int(obj.get("max_batch", cfg.max_batch))
    cfg.calibration_only = bool(obj.get("calibration_only", cfg.calibration_only))
    cfg.force_recalibrate = bool(obj.get("force_recalibrate", cfg.force_recalibrate))
    cfg.force_apply = bool(obj.get("force_apply", cfg.force_apply))

    cfg.require_cuda = bool(obj.get("require_cuda", cfg.require_cuda))
    md = obj.get("mapper_device", None)
    cfg.mapper_device = (str(md) if md is not None else None)

    gate_obj = obj.get("gate", {}) or {}
    # Accept common YAML aliases from the paper-style config.
    # - Tmin / use_adaptive_tmin are used in some configs.
    if "Tmin" in gate_obj and "t_min" not in gate_obj:
        gate_obj["t_min"] = gate_obj["Tmin"]
    if "use_adaptive_tmin" in gate_obj and "adaptive_tmin" not in gate_obj:
        gate_obj["adaptive_tmin"] = gate_obj["use_adaptive_tmin"]
    gate = CorrectionGateConfig()
    gate.p0 = float(gate_obj.get("p0", gate.p0))
    gate.t_min = float(gate_obj.get("t_min", gate.t_min))
    gate.B = int(gate_obj.get("B", gate.B))
    gate.stat_seed = int(gate_obj.get("stat_seed", gate.stat_seed))
    gate.adaptive_tmin = bool(gate_obj.get("adaptive_tmin", gate.adaptive_tmin))
    gate.rho_min = float(gate_obj.get("rho_min", gate.rho_min))
    gate.kappa_min_ratio = float(gate_obj.get("kappa_min_ratio", gate.kappa_min_ratio))
    # safety gate knobs (optional)
    if "require_score_check" in gate_obj:
        gate.require_score_check = bool(gate_obj.get("require_score_check"))
    if "p_score_check_min" in gate_obj:
        gate.p_score_check_min = float(gate_obj.get("p_score_check_min"))
    if "require_score_check_improve" in gate_obj:
        gate.require_score_check_improve = bool(gate_obj.get("require_score_check_improve"))
    gate.eps = float(gate_obj.get("eps", gate.eps))
    cfg.gate = gate
    return cfg


def _make_generation_config(
    *,
    run_cfg: Dict[str, Any],
    decode_kwargs: Optional[Dict[str, object]] = None,
) -> GenerationConfig:
    """Construct a GenerationConfig aligned with baseline sampling.

    Preferred source: run_cfg["sampling"] fields.
    Backward-compat: allow decode_kwargs to override (common key aliases).
    """

    sampling = (run_cfg.get("sampling", {}) or {})

    # Baseline-aligned defaults
    max_new = int(sampling.get("max_new_tokens", 128) or 128)
    n_suffixes = int(sampling.get("n_suffixes", sampling.get("n", 1)) or 1)
    temperature = float(sampling.get("temperature", 0.0) or 0.0)
    top_p = float(sampling.get("top_p", 1.0) or 1.0)

    # Optional overrides from legacy decode_kwargs
    dk = decode_kwargs or {}
    if dk:
        if "max_new_tokens" in dk:
            max_new = int(dk["max_new_tokens"])  # type: ignore[arg-type]
        elif "max_tokens" in dk:
            max_new = int(dk["max_tokens"])  # type: ignore[arg-type]
        elif "max_new" in dk:
            max_new = int(dk["max_new"])  # type: ignore[arg-type]

        if "temperature" in dk:
            temperature = float(dk["temperature"])  # type: ignore[arg-type]
        if "top_p" in dk:
            top_p = float(dk["top_p"])  # type: ignore[arg-type]

        if "n_suffixes" in dk:
            n_suffixes = int(dk["n_suffixes"])  # type: ignore[arg-type]
        elif "n" in dk:
            n_suffixes = int(dk["n"])  # type: ignore[arg-type]

    return GenerationConfig(
        max_new_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        n_suffixes=n_suffixes,
    )


def _pick_trainneg_ids(
    input_texts_jsonl: Path, gt_json: Path, n: int, seed: int
) -> List[str]:
    """Select TrainNeg calibration ids, excluding GT pos/neg to avoid any leakage."""
    # read GT ids
    gt = json.loads(gt_json.read_text(encoding="utf-8"))
    pos = set(map(str, gt.get("pos_ids", [])))
    neg = set(map(str, gt.get("neg_ids", [])))
    banned = pos | neg

    cand = []
    for r in read_jsonl(input_texts_jsonl):
        _id = str(r.get("id"))
        if _id in banned:
            continue
        if int(r.get("label", 0)) == 0:
            cand.append(_id)

    rng = np.random.default_rng(int(seed))
    rng.shuffle(cand)
    return cand[: int(min(len(cand), n))]


def _subset_input_jsonl(input_texts_jsonl: Path, out_jsonl: Path, allowed_ids: Sequence[str]) -> None:
    allowed = set(map(str, allowed_ids))
    rows = [r for r in read_jsonl(input_texts_jsonl) if str(r.get("id")) in allowed]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _load_features_map(features_jsonl: Path, *, zs_dim: Optional[int] = None) -> Dict[str, np.ndarray]:
    m: Dict[str, np.ndarray] = {}
    for r in read_jsonl(features_jsonl):
        _id = str(r.get("id"))
        z = np.asarray(r.get("z"), dtype=np.float64)
        if zs_dim is not None:
            if z.shape[0] < int(zs_dim):
                raise ValueError(
                    f"Feature dim too small for zs_dim: got {z.shape[0]} < {zs_dim} for id={_id} in {features_jsonl}"
                )
            z = z[: int(zs_dim)]
        m[_id] = z
    return m



def _existing_id_set(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    ids: set[str] = set()
    for r in read_jsonl(jsonl_path):
        if "id" in r:
            ids.add(str(r["id"]))
    return ids


def _cuda_cleanup() -> None:
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _fit_mitishifter(
    *,
    run_cfg: Dict[str, Any],
    run_dir: Path,
    mitishift_cfg: MitiShiftConfig,
    input_texts_jsonl: Path,
    gt_json: Path,
    baseline_pairs_perturbed_jsonl: Path,
    baseline_features_jsonl: Path,
    baseline_mapper_dir: Path,
    baseline_critical_dims_json: Path,
    decode_kwargs: Optional[Dict[str, object]] = None,
) -> Dict[str, Any]:
    """Fit score-weighted SVD correction module and return artifact paths + metrics."""

    mitishift_dir = run_dir / "mitishift"
    calib_dir = mitishift_dir / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)

    # Dimensions are derived from the baseline reference features meta.
    # If apply_only_zs=True, mitishift operates ONLY on the Zs block (first mapping_dim).
    zs_dim, feature_dim = _get_mapping_dim_and_feature_dim(baseline_features_jsonl)
    fit_dim = int(zs_dim if mitishift_cfg.apply_only_zs else feature_dim)

    # Baseline critical dims are required for leak-safe calibration feature building.
    base_cd = _read_json(baseline_critical_dims_json)
    baseline_critical_idx = list(map(int, base_cd.get("critical_idx", [])))
    if mitishift_cfg.strict_reuse_critical_dims and len(baseline_critical_idx) == 0:
        raise ValueError(f"[mitishift] baseline critical_dims.json has empty critical_idx: {baseline_critical_dims_json}")

    # deterministic selection of TrainNeg ids
    ids_path = calib_dir / "trainneg_ids.json"
    if ids_path.exists() and not mitishift_cfg.force_recalibrate:
        raw = json.loads(ids_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "ids" in raw:
            ids = list(map(str, raw["ids"]))
        else:
            ids = list(map(str, raw))
    else:
        ids = _pick_trainneg_ids(input_texts_jsonl, gt_json, mitishift_cfg.n_calib, mitishift_cfg.seed)
        write_json_simple(ids_path, {"ids": ids})

    subset_jsonl = calib_dir / "trainneg_input.jsonl"
    if not subset_jsonl.exists() or mitishift_cfg.force_recalibrate:
        _subset_input_jsonl(input_texts_jsonl, subset_jsonl, ids)


    # Use baseline-aligned decoding settings for calibration (no extra sampling tricks).
    gen_cfg = _make_generation_config(run_cfg=run_cfg, decode_kwargs=decode_kwargs)

    # views: include at least 2. Provide conservative, *non-semantic* defaults if missing.
    views = mitishift_cfg.views
    if not views:
        # NOTE: These wrappers are intentionally *format-only* (minimal semantics)
        # so that:
        #   - they can activate post-train/assistant-format shifts on instruct models
        #   - but do NOT reliably perturb base models (helping Base No-Op via the gate)
        views = [
            {"name": "C1_user_tag", "prefix": "User:\n"},
            {"name": "C2_hash_block", "prefix": "###\n"},
            {"name": "C3_xmlish", "prefix": "<text>\n"},
        ]
    env_views = [EnvView(name=v["name"], prefix=v["prefix"]) for v in views]

    # Calibration manifest (helps catch resume mixing / ID drift).
    manifest_path = calib_dir / "manifest.json"
    manifest: Dict[str, Any] = {
        "seed": int(mitishift_cfg.seed),
        "paired_rng": bool(getattr(mitishift_cfg, "paired_rng", False)),
        "paired_rng_salt": str(getattr(mitishift_cfg, "paired_rng_salt", "mitishift_paired_rng_v1")),
        "n_calib": int(mitishift_cfg.n_calib),
        "apply_only_zs": bool(mitishift_cfg.apply_only_zs),
        "forbid_gt_in_calibration": bool(mitishift_cfg.forbid_gt_in_calibration),
        "strict_reuse_critical_dims": bool(mitishift_cfg.strict_reuse_critical_dims),
        "dims": {"zs_dim": int(zs_dim), "feature_dim": int(feature_dim), "fit_dim": int(fit_dim)},
        "baseline_critical_dims": {"path": str(baseline_critical_dims_json), "critical_idx": baseline_critical_idx},
        "inputs": {
            "input_texts": _fingerprint_file(input_texts_jsonl),
            "gt_json": _fingerprint_file(gt_json),
            "baseline_pairs_perturbed": _fingerprint_file(baseline_pairs_perturbed_jsonl),
            "baseline_features": _fingerprint_file(baseline_features_jsonl),
            "baseline_mapper_dir": str(baseline_mapper_dir),
        },
        "gen_cfg": {
            "max_new_tokens": int(gen_cfg.max_new_tokens),
            "temperature": float(gen_cfg.temperature),
            "top_p": float(gen_cfg.top_p),
            "n_suffixes": int(gen_cfg.n_suffixes),
        },
        "views": [{"name": v.name, "prefix": v.prefix} for v in env_views],
        "shift_basis": {
            "energy_tau": float(mitishift_cfg.tau),
            "rank_cap": int(getattr(mitishift_cfg, 'shared_k_max', 16)),
        },
        "bounded_correction": {
            "strength": float(getattr(mitishift_cfg, 'strength', 0.9)),
        },
        "gate": {
            "p0": float(mitishift_cfg.gate.p0),
            "t_min": float(mitishift_cfg.gate.t_min),
            "B": int(mitishift_cfg.gate.B),
            "stat_seed": int(mitishift_cfg.gate.stat_seed),
            "adaptive_tmin": bool(mitishift_cfg.gate.adaptive_tmin),
            "rho_min": float(mitishift_cfg.gate.rho_min),
            "kappa_min_ratio": float(mitishift_cfg.gate.kappa_min_ratio),
            "require_score_check": bool(mitishift_cfg.gate.require_score_check),
            "p_score_check_min": float(mitishift_cfg.gate.p_score_check_min),
            "require_score_check_improve": bool(mitishift_cfg.gate.require_score_check_improve),
            "eps": float(mitishift_cfg.gate.eps),
            "ridge": float(mitishift_cfg.gate.ridge),
            "shrinkage": float(mitishift_cfg.gate.shrinkage),
        },
        "env": {"MITISHIFT_BASIS_SELECTION": "score_weighted_svd_energy"},
        "trainneg_ids": {"path": str(ids_path), "n": int(len(ids)), "sample": ids[:10]},
        "envs": {},
    }
    manifest = _assert_manifest_compatible(manifest_path=manifest_path, expected=manifest, allow_upgrade=True)
    try:
        write_json_simple(manifest_path, manifest)
    except Exception:
        pass

    # generate env pairs + features (Z0 is always the baseline reference view)
    Z0_all = _load_features_map(baseline_features_jsonl, zs_dim=fit_dim)

    # Decide device for mapper/features extraction.
    feat_device = mitishift_cfg.mapper_device or str((run_cfg.get("run", {}) or {}).get("device", "cuda"))
    if mitishift_cfg.require_cuda:
        if torch is None or not bool(getattr(torch, "cuda", None)) or not torch.cuda.is_available():
            raise RuntimeError("[mitishift] require_cuda=true but torch.cuda is not available")
        if not str(feat_device).startswith("cuda"):
            raise RuntimeError(f"[mitishift] require_cuda=true but mapper_device='{feat_device}' is not a CUDA device")

    # Plan per-environment artifact paths.
    env_items: List[Tuple[EnvView, Path, Path, Path, Path, Path]] = []
    for env in env_views:
        env_dir = calib_dir / env.name
        po = env_dir / "pairs_original.jsonl"
        pp = env_dir / "pairs_perturbed.jsonl"
        feat_dir = env_dir / "features"
        feat = feat_dir / "features.jsonl"
        env_items.append((env, env_dir, po, pp, feat_dir, feat))

    # --- Phase 1: generate calibration pairs (requires target LLM) ---
    need_gen = bool(mitishift_cfg.force_recalibrate)
    if not need_gen:
        for _, _, po, pp, _, _ in env_items:
            if (len(_existing_id_set(po)) < len(ids)) or (len(_existing_id_set(pp)) < len(ids)):
                need_gen = True
                break

    if need_gen:
        target = create_target_client(run_cfg)
        for env, env_dir, po, pp, feat_dir, feat in tqdm(env_items, desc='mitishift generate', unit='view', dynamic_ncols=True):
            env_dir.mkdir(parents=True, exist_ok=True)
            feat_dir.mkdir(parents=True, exist_ok=True)

            generate_pairs_for_env(
                env=env,
                input_jsonl=subset_jsonl,
                out_pairs_original_jsonl=po,
                target=target,
                gen_cfg=gen_cfg,
                paired_rng=bool(getattr(mitishift_cfg, 'paired_rng', False)),
                paired_rng_base_seed=int(mitishift_cfg.seed),
                paired_rng_salt=str(getattr(mitishift_cfg, 'paired_rng_salt', 'mitishift_paired_rng_v1')),
                max_batch=mitishift_cfg.max_batch,
                resume=not mitishift_cfg.force_recalibrate,
            )

            if mitishift_cfg.reuse_baseline_perturbations:
                generate_pairs_perturbed_for_env(
                    env=env,
                    baseline_pairs_perturbed_jsonl=baseline_pairs_perturbed_jsonl,
                    out_pairs_perturbed_jsonl=pp,
                    target=target,
                    gen_cfg=gen_cfg,
                    paired_rng=bool(getattr(mitishift_cfg, 'paired_rng', False)),
                    paired_rng_base_seed=int(mitishift_cfg.seed),
                    paired_rng_salt=str(getattr(mitishift_cfg, 'paired_rng_salt', 'mitishift_paired_rng_v1')),
                    max_batch=mitishift_cfg.max_batch,
                    allowed_ids=ids,
                    resume=not mitishift_cfg.force_recalibrate,
                )
            else:
                raise ValueError("reuse_baseline_perturbations=false is not supported in this build")

            # Strict ID guard: generated pair files must ONLY contain the selected TrainNeg ids.
            _assert_jsonl_ids(po, allowed_ids=ids, min_count=len(ids), context=f"{env.name}/pairs_original")
            _assert_jsonl_ids(pp, allowed_ids=ids, min_count=len(ids), context=f"{env.name}/pairs_perturbed")

            # Update manifest progressively.
            try:
                manifest["envs"][env.name] = {
                    "pairs_original": _fingerprint_file(po),
                    "pairs_perturbed": _fingerprint_file(pp),
                }
                write_json_simple(manifest_path, manifest)
            except Exception:
                pass

        # Free the large target LLM before mapper-based feature extraction to avoid silent CPU fallback.
        try:
            del target
        except Exception:
            pass
        _cuda_cleanup()

    # --- Phase 2: build features and estimate shifts (mapper may use GPU) ---
    for env, env_dir, po, pp, feat_dir, feat in tqdm(env_items, desc='mitishift features', unit='view', dynamic_ncols=True):
        env_dir.mkdir(parents=True, exist_ok=True)
        feat_dir.mkdir(parents=True, exist_ok=True)
        feat.parent.mkdir(parents=True, exist_ok=True)

        # Build features for this env; MUST reuse baseline critical dims.
        gt_for_build = None if bool(mitishift_cfg.forbid_gt_in_calibration) else gt_json
        build_features(
            pairs_original_jsonl=po,
            pairs_perturbed_jsonl=pp,
            mapper_dir=baseline_mapper_dir,
            out_features_jsonl=feat,
            cfg=run_cfg.get("features", {}),
            device=str(feat_device),
            ground_truth_json=gt_for_build,
            critical_dims_json=baseline_critical_dims_json,
            strict_reuse_critical_dims=bool(mitishift_cfg.strict_reuse_critical_dims),
        )

        # Strict ID guard and strict mask reuse guard.
        _assert_jsonl_ids(feat, allowed_ids=ids, min_count=len(ids), context=f"{env.name}/features")
        meta = _read_features_meta(feat)
        if bool(mitishift_cfg.strict_reuse_critical_dims):
            src = str(meta.get("critical_idx_source", ""))
            if src != "reuse":
                raise ValueError(
                    f"[mitishift] calibration features must reuse baseline critical dims; got source='{src}' "
                    f"for env={env.name} path={feat.parent / 'features_meta.json'}"
                )

            cd = list(map(int, meta.get("critical_idx", [])))
            if cd != baseline_critical_idx:
                raise ValueError(
                    f"[mitishift] calibration critical_idx differs from baseline critical_idx for env={env.name}. "
                    f"This indicates mask drift / potential leakage."
                )

        # Update manifest progressively.
        try:
            manifest["envs"].setdefault(env.name, {})
            manifest["envs"][env.name].update(
                {
                    "features": _fingerprint_file(feat),
                    "features_meta": {
                        "critical_idx_source": str(meta.get("critical_idx_source", "")),
                        "zc_dim_selected": meta.get("zc_dim_selected", None),
                        "mapping_dim": meta.get("mapping_dim", None),
                        "feature_dim": meta.get("feature_dim", None),
                    },
                }
            )
            write_json_simple(manifest_path, manifest)
        except Exception:
            pass


    # ------------------------------------------------------------------
    # MitiShift main path: score-weighted shift matrix + SVD basis.
    # ------------------------------------------------------------------
    # The selected probing views have already been written into the config by
    # the external view-selection workflow. Here we compute detector scores for
    # the original-format calibration texts and for each selected view using the
    # saved baseline ProtoNet. This gives q(z_{s,0}) and q(z_{s,e}) without
    # changing the detector family or retraining a new scorer.
    score_dir = calib_dir / "scores"
    baseline_scores_path = score_dir / "original.jsonl"
    score_features_with_saved_protonet(
        reference_features_jsonl=baseline_features_jsonl,
        target_features_jsonl=baseline_features_jsonl,
        ground_truth_json=gt_json,
        classifier_dir=run_dir / "classifier",
        cfg=run_cfg.get("classifier", {}),
        output_jsonl=baseline_scores_path,
        ids_filter=set(ids),
    )
    baseline_scores = load_score_map(baseline_scores_path)

    view_scores: Dict[str, Dict[str, float]] = {}
    view_score_files: Dict[str, str] = {}
    view_feature_maps: Dict[str, Dict[str, np.ndarray]] = {}
    for env, _, _, _, _, feat in env_items:
        score_path = score_dir / f"{env.name}.jsonl"
        score_features_with_saved_protonet(
            reference_features_jsonl=baseline_features_jsonl,
            target_features_jsonl=feat,
            ground_truth_json=gt_json,
            classifier_dir=run_dir / "classifier",
            cfg=run_cfg.get("classifier", {}),
            output_jsonl=score_path,
            ids_filter=set(ids),
        )
        view_scores[env.name] = load_score_map(score_path)
        view_score_files[env.name] = str(score_path)
        # Use the same fit block that will be corrected. If apply_only_zs=True,
        # only the Zs block enters S; otherwise the full feature vector enters S.
        view_feature_maps[env.name] = _load_features_map(feat, zs_dim=fit_dim)

    S, shift_meta = build_score_weighted_shift_matrix(
        ids=ids,
        baseline_features=Z0_all,
        view_features=view_feature_maps,
        baseline_scores=baseline_scores,
        view_scores=view_scores,
    )
    shift_meta["baseline_scores"] = str(baseline_scores_path)
    shift_meta["view_scores"] = view_score_files
    shift_meta["selected_views"] = [{"name": v.name, "prefix": v.prefix} for v in env_views]
    write_json_simple(mitishift_dir / "fpp_by_view.json", {"views": shift_meta.get("views", []), "selected_views": shift_meta["selected_views"]})
    write_json_simple(mitishift_dir / "selected_views.json", {"selected_views": shift_meta["selected_views"]})
    write_json_simple(mitishift_dir / "shift_matrix_meta.json", shift_meta)
    np.savez_compressed(mitishift_dir / "shift_sample_matrix.npz", S=S.astype(np.float32))

    rank_cap = int(getattr(mitishift_cfg, "shared_k_max", 16) or 16)
    if rank_cap <= 0:
        rank_cap = 8
    U_shared, basis_meta = svd_shared_shift_basis(
        S,
        energy_tau=float(getattr(mitishift_cfg, "tau", 0.95)),
        rank_cap=rank_cap,
        min_rank=1,
    )
    d = int(fit_dim)
    pass_gate = bool(S.shape[0] > 0 and U_shared.shape[1] > 0)
    requested_strength = float(getattr(mitishift_cfg, "strength", 0.9))
    alpha = requested_strength if pass_gate else 0.0
    M = bounded_linear_correction(U_shared, strength=alpha)
    b = np.zeros((d,), dtype=np.float64)

    gate_metrics = {
        "type": "mitishift_minimal_safety_gate",
        "gate_pass": bool(pass_gate),
        "alpha": float(alpha),
        "reason": "ok" if pass_gate else "no_positive_score_weighted_shift",
        "n_shift_rows": int(S.shape[0]),
        "basis_rank": int(U_shared.shape[1]),
    }

    fit_metrics = {
        "type": "mitishift_score_weighted_svd_correction",
        "dims": {
            "zs_dim": int(zs_dim),
            "feature_dim": int(feature_dim),
            "fit_dim": int(fit_dim),
            "apply_only_zs": bool(mitishift_cfg.apply_only_zs),
        },
        "shift_matrix": {
            "path": str(mitishift_dir / "shift_sample_matrix.npz"),
            "meta_path": str(mitishift_dir / "shift_matrix_meta.json"),
            "n_rows": int(S.shape[0]),
            "fit_dim": int(d),
            "definition": shift_meta.get("definition"),
        },
        "fpp": {
            "path": str(mitishift_dir / "fpp_by_view.json"),
            "views": shift_meta.get("views", []),
        },
        "shared_shift_basis": basis_meta,
        "correction": {
            "formula": "M = I - lambda * B B^T",
            "strength_lambda_requested": float(requested_strength),
            "strength_lambda_applied": float(alpha),
            "matrix_path": str(mitishift_dir / "P_final.npz"),
            "proj_strength_fro": float(np.linalg.norm(M - np.eye(M.shape[0]), ord="fro") / float(max(1, M.shape[0]))),
            "b_norm": float(np.linalg.norm(b)),
        },
        "gate": gate_metrics,
        "n_trainneg": int(len(ids)),
        "n_views": int(len(env_views)),
    }

    # Persist the bounded linear correction matrix.
    art_npz = mitishift_dir / "P_final.npz"
    save_npz(
        art_npz,
        U_shared=U_shared.astype(np.float64),
        M=M.astype(np.float64),
        b=b.astype(np.float64),
        zs_dim=np.array([int(zs_dim)], dtype=np.int64),
        feature_dim=np.array([int(feature_dim)], dtype=np.int64),
        fit_dim=np.array([int(fit_dim)], dtype=np.int64),
        apply_only_zs=np.array([1 if bool(mitishift_cfg.apply_only_zs) else 0], dtype=np.int64),
        alpha=np.array([float(alpha)], dtype=np.float64),
    )
    write_json_simple(mitishift_dir / "gate_metrics.json", gate_metrics)
    write_json_simple(mitishift_dir / "fit_metrics.json", fit_metrics)
    write_json_simple(
        mitishift_dir / "mitishift_config_resolved.json",
        json.loads(json.dumps(mitishift_cfg, default=lambda o: o.__dict__)),
    )

    return {
        "artifact_npz": str(art_npz),
        "fit_metrics": fit_metrics,
        "gate": gate_metrics,
    }


def _apply_mitishift_to_features(features_in: Path, features_out: Path, artifact_npz: Path) -> None:
    art = load_npz(artifact_npz)
    M = art["M"].astype(np.float64)
    b = art["b"].astype(np.float64)

    # Optional metadata (kept for correctness checks and safe partial application).
    apply_only_zs = False
    fit_dim = int(M.shape[0])
    try:
        if "apply_only_zs" in art:
            apply_only_zs = bool(int(np.asarray(art["apply_only_zs"]).reshape(-1)[0]))
        if "fit_dim" in art:
            fit_dim = int(np.asarray(art["fit_dim"]).reshape(-1)[0])
    except Exception:
        apply_only_zs = False
        fit_dim = int(M.shape[0])

    if M.shape[0] != M.shape[1]:
        raise ValueError(f"[mitishift] M must be square; got {M.shape}")
    if b.shape[0] != M.shape[0]:
        raise ValueError(f"[mitishift] b dim mismatch: b={b.shape} M={M.shape}")

    features_out.parent.mkdir(parents=True, exist_ok=True)
    out_f = features_out.open("w", encoding="utf-8")
    for r in tqdm(read_jsonl(features_in), desc='mitishift apply', unit='ex', dynamic_ncols=True):
        z_full = np.asarray(r.get("z"), dtype=np.float64)
        if z_full.ndim != 1:
            raise ValueError(f"[mitishift] Invalid z shape={z_full.shape} for id={r.get('id')}")

        if apply_only_zs:
            if z_full.shape[0] < fit_dim:
                raise ValueError(
                    f"[mitishift] Feature vector too small for fit_dim={fit_dim}: got {z_full.shape[0]} for id={r.get('id')}"
                )
            zs = z_full[:fit_dim]
            zs2 = (b + M @ zs).astype(np.float32)
            # Keep the remainder (Zec / other blocks) unchanged.
            rest = z_full[fit_dim:].astype(np.float32)
            z2 = np.concatenate([zs2, rest], axis=0)
        else:
            if z_full.shape[0] != fit_dim:
                raise ValueError(
                    f"[mitishift] Feature dim mismatch: expected {fit_dim}, got {z_full.shape[0]} for id={r.get('id')}"
                )
            z2 = (b + M @ z_full).astype(np.float32)

        r2 = dict(r)
        r2["z"] = z2.tolist()
        out_f.write(json.dumps(r2, ensure_ascii=False) + "\n")
    out_f.close()


def maybe_run_mitishift(
    *,
    run_cfg: Dict[str, Any],
    run_dir: Path,
    baseline_features_jsonl: Path,
    baseline_pairs_perturbed_jsonl: Path,
    baseline_mapper_dir: Path,
    gt_json: Path,
    input_texts_jsonl: Path,
    decode_kwargs: Optional[Dict[str, object]] = None,
) -> Optional[Dict[str, Any]]:
    """Optional MitiShift calibration and correction pipeline.

    - Fits score-weighted shared-shift correction on known non-training calibration texts.
    - Applies the bounded linear correction to original-format baseline features.
    - Re-runs the same VeilProbe classifier recipe on corrected features.

    All artifacts are written under <run_dir>/mitishift.
    """

    mitishift_cfg = _as_mitishift_cfg(run_cfg.get("mitishift_correction") or run_cfg.get("mitishift"))
    if not mitishift_cfg.enabled:
        return None

    set_seed(mitishift_cfg.seed)

    mitishift_dir = run_dir / "mitishift"
    mitishift_dir.mkdir(parents=True, exist_ok=True)

    baseline_critical_dims_json = baseline_features_jsonl.parent / "critical_dims.json"
    if not baseline_critical_dims_json.exists():
        raise FileNotFoundError(
            "Missing baseline critical-dims file (required for TrainNeg-only MitiShift calibration): "
            f"{baseline_critical_dims_json}"
        )

    artifact_npz = mitishift_dir / "P_final.npz"
    fit_out: Dict[str, Any]
    if artifact_npz.exists() and not mitishift_cfg.force_recalibrate:
        fit_out = {
            "artifact_npz": str(artifact_npz),
            "fit_metrics": json.loads((mitishift_dir / "fit_metrics.json").read_text(encoding="utf-8"))
            if (mitishift_dir / "fit_metrics.json").exists()
            else {},
            "gate": json.loads((mitishift_dir / "gate_metrics.json").read_text(encoding="utf-8"))
            if (mitishift_dir / "gate_metrics.json").exists()
            else {},
        }
    else:
        fit_out = _fit_mitishifter(
            run_cfg=run_cfg,
            run_dir=run_dir,
            mitishift_cfg=mitishift_cfg,
            input_texts_jsonl=input_texts_jsonl,
            gt_json=gt_json,
            baseline_pairs_perturbed_jsonl=baseline_pairs_perturbed_jsonl,
            baseline_features_jsonl=baseline_features_jsonl,
            baseline_mapper_dir=baseline_mapper_dir,
            baseline_critical_dims_json=baseline_critical_dims_json,
            decode_kwargs=decode_kwargs,
        )

    if mitishift_cfg.calibration_only:
        return {
            "fit": fit_out,
            "calibration_only": True,
            "artifact_npz": fit_out["artifact_npz"],
            "message": "Calibration completed; correction was not applied because calibration_only=true.",
        }

    # Apply
    features_out = mitishift_dir / "features_corrected.jsonl"
    if (not features_out.exists()) or mitishift_cfg.force_apply:
        _apply_mitishift_to_features(baseline_features_jsonl, features_out, Path(fit_out["artifact_npz"]))

    # Re-run classifier (same config)
    clf_out_dir = mitishift_dir / "classifier"
    clf_metrics = train_protonet(
        features_jsonl=features_out,
        ground_truth_json=gt_json,
        cfg=run_cfg.get("classifier", {}),
        out_dir=clf_out_dir,
        force=mitishift_cfg.force_apply,
    )
    write_json_simple(mitishift_dir / "metrics_corrected.json", clf_metrics)

    return {
        "fit": fit_out,
        "metrics_corrected": clf_metrics,
        "artifact_npz": fit_out["artifact_npz"],
        "features_corrected": str(features_out),
        "classifier_dir": str(clf_out_dir),
    }
