"""Score-weighted shift matrix and bounded linear correction for MitiShift.

This module implements the main correction described in the paper:

    h_{s,e} = max(0, q_{s,e} - q_{s,0}) * (z_{s,e} - z_{s,0})

Rows h_{s,e} are stacked into S. The right singular vectors of S form the
shared-shift basis B. The bounded correction is I - lambda B B^T.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_feature_map(features_jsonl: Path, *, fit_dim: Optional[int] = None) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for row in read_jsonl(Path(features_jsonl)):
        if "id" not in row or "z" not in row:
            continue
        z = np.asarray(row["z"], dtype=np.float64).reshape(-1)
        if fit_dim is not None:
            if z.shape[0] < int(fit_dim):
                raise ValueError(f"feature dim {z.shape[0]} < fit_dim {fit_dim} for id={row.get('id')} in {features_jsonl}")
            z = z[: int(fit_dim)]
        out[str(row["id"])] = z
    if not out:
        raise ValueError(f"No features loaded from {features_jsonl}")
    return out


def load_score_map(scores_jsonl: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in read_jsonl(Path(scores_jsonl)):
        if "id" not in row or "score" not in row:
            continue
        out[str(row["id"])] = float(row["score"])
    if not out:
        raise ValueError(f"No scores loaded from {scores_jsonl}")
    return out


def build_score_weighted_shift_matrix(
    *,
    ids: Sequence[str],
    baseline_features: Mapping[str, np.ndarray],
    view_features: Mapping[str, Mapping[str, np.ndarray]],
    baseline_scores: Mapping[str, float],
    view_scores: Mapping[str, Mapping[str, float]],
    min_positive_shift: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct S from positive score shifts on known non-training texts.

    Each retained row is max(0, q_view - q_original) times the feature delta.
    Rows with non-positive score shift are excluded.
    """

    rows: List[np.ndarray] = []
    row_meta: List[Dict[str, Any]] = []
    per_view: List[Dict[str, Any]] = []
    dim: Optional[int] = None

    for view_name, fmap in view_features.items():
        smap = view_scores.get(view_name)
        if smap is None:
            raise KeyError(f"Missing score map for view {view_name}")
        shifts: List[float] = []
        n_aligned = 0
        n_positive = 0
        weight_sum = 0.0
        for sample_id in ids:
            sid = str(sample_id)
            if sid not in baseline_features or sid not in fmap or sid not in baseline_scores or sid not in smap:
                continue
            z0 = np.asarray(baseline_features[sid], dtype=np.float64).reshape(-1)
            ze = np.asarray(fmap[sid], dtype=np.float64).reshape(-1)
            if z0.shape != ze.shape:
                raise ValueError(f"Feature-shape mismatch for id={sid}, view={view_name}: {z0.shape} vs {ze.shape}")
            if dim is None:
                dim = int(z0.shape[0])
            dq = float(smap[sid]) - float(baseline_scores[sid])
            shifts.append(dq)
            n_aligned += 1
            w = max(0.0, dq)
            if w <= float(min_positive_shift):
                continue
            h = w * (ze - z0)
            rows.append(h.astype(np.float64))
            row_meta.append({"id": sid, "view": str(view_name), "score_shift": float(dq), "weight": float(w)})
            n_positive += 1
            weight_sum += float(w)
        arr = np.asarray(shifts, dtype=np.float64)
        pos = np.maximum(0.0, arr) if arr.size else np.asarray([], dtype=np.float64)
        per_view.append(
            {
                "view": str(view_name),
                "n_aligned": int(n_aligned),
                "n_positive": int(n_positive),
                "fpp": float(np.mean(pos)) if pos.size else 0.0,
                "mean_shift": float(np.mean(arr)) if arr.size else 0.0,
                "q95_shift": float(np.quantile(arr, 0.95)) if arr.size else 0.0,
                "positive_shift_fraction": float(np.mean(arr > 0.0)) if arr.size else 0.0,
                "weight_sum": float(weight_sum),
            }
        )

    if dim is None:
        raise ValueError("No aligned calibration features/scores were found")
    if rows:
        S = np.stack(rows, axis=0).astype(np.float64)
    else:
        S = np.zeros((0, int(dim)), dtype=np.float64)

    meta = {
        "definition": "Rows are h_{s,e}=max(0,q_{s,e}-q_{s,0})*(z_{s,e}-z_{s,0}) on known non-training texts.",
        "n_rows": int(S.shape[0]),
        "fit_dim": int(dim),
        "n_ids_requested": int(len(ids)),
        "views": per_view,
        "retained_rows_preview": row_meta[:50],
    }
    return S, meta


def svd_shared_shift_basis(
    S: np.ndarray,
    *,
    energy_tau: float = 0.95,
    rank_cap: Optional[int] = None,
    min_rank: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return right-singular-vector basis B selected by cumulative energy."""

    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"S must be 2D, got shape {S.shape}")
    d = int(S.shape[1])
    if S.shape[0] == 0:
        return np.zeros((d, 0), dtype=np.float64), {
            "rank": 0,
            "energy_tau": float(energy_tau),
            "rank_cap": int(rank_cap) if rank_cap is not None else None,
            "singular_values": [],
            "energy_retained": 0.0,
            "reason": "empty_shift_matrix",
        }

    # Centering is intentionally not applied: the rows are already directed score-increasing shifts.
    _, singular_values, vt = np.linalg.svd(S, full_matrices=False)
    energy = singular_values.astype(np.float64) ** 2
    total = float(np.sum(energy))
    if total <= 1e-12:
        return np.zeros((d, 0), dtype=np.float64), {
            "rank": 0,
            "energy_tau": float(energy_tau),
            "rank_cap": int(rank_cap) if rank_cap is not None else None,
            "singular_values": singular_values.astype(float).tolist(),
            "energy_retained": 0.0,
            "reason": "zero_energy_shift_matrix",
        }

    cumulative = np.cumsum(energy) / total
    k = int(np.searchsorted(cumulative, float(energy_tau), side="left") + 1)
    k = max(int(min_rank), k)
    if rank_cap is not None and int(rank_cap) > 0:
        k = min(k, int(rank_cap))
    k = min(k, vt.shape[0])
    B = vt[:k].T.copy().astype(np.float64)
    retained = float(np.sum(energy[:k]) / total)
    return B, {
        "rank": int(k),
        "energy_tau": float(energy_tau),
        "rank_cap": int(rank_cap) if rank_cap is not None else None,
        "singular_values": singular_values[: min(20, len(singular_values))].astype(float).tolist(),
        "energy_retained": retained,
        "reason": "ok",
    }


def bounded_linear_correction(B: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
    """Return M = I - lambda B B^T for column-vector application z' = M z."""

    B = np.asarray(B, dtype=np.float64)
    if B.ndim != 2:
        raise ValueError(f"B must be 2D, got {B.shape}")
    lam = float(strength)
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"correction strength must be in [0,1], got {lam}")
    d = int(B.shape[0])
    I = np.eye(d, dtype=np.float64)
    if B.shape[1] == 0 or lam == 0.0:
        return I
    return I - lam * (B @ B.T)
