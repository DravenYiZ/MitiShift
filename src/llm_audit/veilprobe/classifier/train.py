from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from llm_audit.utils.jsonl import read_jsonl, write_jsonl


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sq_euclid(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a: [B, D], b: [K, D] -> [B, K]
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(dim=-1)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_target: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = np.where(fpr <= fpr_target)[0]
    if ok.size == 0:
        return 0.0
    return float(tpr[ok].max())


@dataclass
class ProtoTrainHyper:
    n_support: int = 10
    n_query: int = 10
    episodes: int = 400

    # paper uses SGD
    lr: float = 1e-2
    momentum: float = 0.9
    weight_decay: float = 0.0


@dataclass
class IBHyper:
    enabled: bool = True
    beta: float = 1e-3
    latent_dim: int = 256


class _IBEncoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x).clamp(-10.0, 10.0)
        if self.training:
            eps = torch.randn_like(mu)
            z = mu + torch.exp(0.5 * logvar) * eps
        else:
            z = mu
        kl = 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=-1)  # [B]
        return z, mu, kl


class _Embedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, ib: IBHyper):
        super().__init__()
        self.ib = ib
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        if ib.enabled:
            self.head = _IBEncoder(hidden_dim, ib.latent_dim)
            self.out_dim = ib.latent_dim
        else:
            self.head = nn.Linear(hidden_dim, hidden_dim)
            self.out_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        if self.ib.enabled:
            z_tilde, _, kl = self.head(h)
            return z_tilde, kl.mean()
        z = self.head(h)
        return z, torch.tensor(0.0, device=x.device)

    @torch.no_grad()
    def forward_mean(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        h = self.backbone(x)
        if self.ib.enabled:
            return self.head.fc_mu(h)
        return self.head(h)


def _read_features(features_jsonl: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    ids: List[str] = []
    y: List[int] = []
    X: List[np.ndarray] = []
    for row in read_jsonl(features_jsonl):
        ids.append(str(row["id"]))
        y.append(int(row["label"]))
        z = np.asarray(row["z"], dtype=np.float32)
        X.append(z)
    Xn = np.stack(X, axis=0).astype(np.float32)
    yn = np.asarray(y, dtype=np.int64)
    # Defensive: keep legacy behavior
    Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
    return ids, yn, Xn


def _normalize_arrays(
    *,
    mode: str,
    X_all: np.ndarray,
    X_gt: np.ndarray,
    X_ev: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Optional normalization to stabilize ProtoNet/IB training.

    Defaults to 'none' to preserve baseline behavior.

    Recommended:
      - zscore_gt: standardize using GT subset stats (no leakage, stable)
      - l2: per-sample L2 normalization
    """
    m = (mode or "none").lower().strip()
    if m in ("", "none"):
        return X_all, X_gt, X_ev

    if m == "zscore_gt":
        mu = X_gt.mean(axis=0, keepdims=True)
        sd = X_gt.std(axis=0, keepdims=True)
        sd = np.where(sd < eps, 1.0, sd)
        return (X_all - mu) / sd, (X_gt - mu) / sd, (X_ev - mu) / sd

    if m == "zscore_all":
        mu = X_all.mean(axis=0, keepdims=True)
        sd = X_all.std(axis=0, keepdims=True)
        sd = np.where(sd < eps, 1.0, sd)
        return (X_all - mu) / sd, (X_gt - mu) / sd, (X_ev - mu) / sd

    if m == "l2":

        def _l2(a: np.ndarray) -> np.ndarray:
            n = np.linalg.norm(a, axis=1, keepdims=True)
            n = np.where(n < 1e-12, 1.0, n)
            return a / n

        return _l2(X_all), _l2(X_gt), _l2(X_ev)

    raise ValueError(f"Unknown classifier.normalize: {mode}")


def train_protonet(
    *,
    features_jsonl: str | Path,
    out_dir: str | Path,
    cfg: dict,
    ground_truth_json: str | Path | None = None,
    force: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    if metrics_path.exists() and not force:
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    ids, y_all, X_all = _read_features(Path(features_jsonl))

    seed = int((cfg or {}).get("seed", 42))
    _seed_everything(seed)
    rng = np.random.RandomState(seed)

    # GT ids
    if ground_truth_json is None:
        gt_path = out_dir.parent / "ground_truth.json"
    else:
        gt_path = Path(ground_truth_json)
    gt = _read_json(gt_path)
    pos_ids = list(gt.get("pos_ids", []))
    neg_ids = list(gt.get("neg_ids", []))
    if len(pos_ids) == 0 or len(neg_ids) == 0:
        raise ValueError(f"Invalid ground truth file: {gt_path}")

    id2idx = {i: k for k, i in enumerate(ids)}
    pos_idx = [id2idx[i] for i in pos_ids if i in id2idx]
    neg_idx = [id2idx[i] for i in neg_ids if i in id2idx]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise ValueError(f"Not enough GT samples found in features: pos={len(pos_idx)}, neg={len(neg_idx)}")

    gt_idx = np.array(pos_idx + neg_idx, dtype=np.int64)
    y_gt = y_all[gt_idx]
    X_gt = X_all[gt_idx]

    # eval = all - GT
    mask_eval = np.ones((len(ids),), dtype=bool)
    mask_eval[gt_idx] = False
    eval_idx = np.where(mask_eval)[0]
    y_ev = y_all[eval_idx]
    X_ev = X_all[eval_idx]

    # Optional normalization (default off)
    norm_mode = str((cfg or {}).get("normalize", "none"))
    norm_eps = float((cfg or {}).get("normalize_eps", 1e-6) or 1e-6)
    X_all, X_gt, X_ev = _normalize_arrays(mode=norm_mode, X_all=X_all, X_gt=X_gt, X_ev=X_ev, eps=norm_eps)

    # Defensive again after normalization
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_gt = np.nan_to_num(X_gt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_ev = np.nan_to_num(X_ev, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    fail_on_nan = bool((cfg or {}).get("fail_on_nan", False))
    write_predictions = bool((cfg or {}).get("write_predictions", False))

    def _maybe_fail(t: torch.Tensor, name: str) -> None:
        if fail_on_nan and (not torch.isfinite(t).all()):
            bad = t[~torch.isfinite(t)]
            ex = bad[:5].detach().cpu().numpy().tolist()
            raise RuntimeError(f"[train_protonet] Non-finite values detected in {name}. examples={ex}")

    # hyperparams (NOTE: this is the true schema read by step1_veilprobe.py)
    pconf = ProtoTrainHyper(
        n_support=int(((cfg or {}).get("prototypical", {}) or {}).get("n_support", 10)),
        n_query=int(((cfg or {}).get("prototypical", {}) or {}).get("n_query", 10)),
        episodes=int(((cfg or {}).get("prototypical", {}) or {}).get("episodes", 400)),
        lr=float((cfg or {}).get("lr", 1e-2)),
        momentum=float((cfg or {}).get("momentum", 0.9)),
        weight_decay=float((cfg or {}).get("weight_decay", 0.0)),
    )
    ibcfg = (cfg or {}).get("ib", {}) or {}
    ib = IBHyper(
        enabled=bool(ibcfg.get("enabled", True)),
        beta=float(ibcfg.get("beta", 1e-3)),
        latent_dim=int(ibcfg.get("latent_dim", 256)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = int(X_all.shape[1])
    hidden_dim = int((cfg or {}).get("hidden_dim", 512))

    model = _Embedder(in_dim=in_dim, hidden_dim=hidden_dim, ib=ib).to(device)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=pconf.lr,
        momentum=pconf.momentum,
        weight_decay=pconf.weight_decay,
    )

    gt_pos = np.where(y_gt == 1)[0]
    gt_neg = np.where(y_gt == 0)[0]
    need = pconf.n_support + pconf.n_query
    if gt_pos.size < need or gt_neg.size < need:
        raise ValueError(
            f"GT too small for episodic config: pos={gt_pos.size}, neg={gt_neg.size}, need={need} per class. "
            f"Reduce n_support/n_query or increase ground_truth.total."
        )

    X_gt_t = torch.from_numpy(X_gt).float().to(device)

    # episodic training
    model.train()
    for _ in range(int(pconf.episodes)):
        sp = rng.choice(gt_pos, size=pconf.n_support, replace=False)
        sn = rng.choice(gt_neg, size=pconf.n_support, replace=False)

        qp_pool = [i for i in gt_pos if i not in set(sp)]
        qn_pool = [i for i in gt_neg if i not in set(sn)]
        qp = rng.choice(qp_pool, size=pconf.n_query, replace=False)
        qn = rng.choice(qn_pool, size=pconf.n_query, replace=False)

        s_idx = np.concatenate([sp, sn], axis=0).astype(np.int64)
        q_idx = np.concatenate([qp, qn], axis=0).astype(np.int64)
        y_q = np.concatenate(
            [np.ones((pconf.n_query,), dtype=np.int64), np.zeros((pconf.n_query,), dtype=np.int64)],
            axis=0,
        )

        s_idx_t = torch.from_numpy(s_idx).long().to(device)
        q_idx_t = torch.from_numpy(q_idx).long().to(device)

        support = X_gt_t.index_select(0, s_idx_t)
        query = X_gt_t.index_select(0, q_idx_t)
        y_q_t = torch.from_numpy(y_q).long().to(device)

        z_s, kl_s = model(support)
        z_q, kl_q = model(query)

        _maybe_fail(z_s, "z_s (train)")
        _maybe_fail(z_q, "z_q (train)")

        # Keep legacy robustness: clamp non-finite to 0 for production
        z_s = torch.nan_to_num(z_s, nan=0.0, posinf=0.0, neginf=0.0)
        z_q = torch.nan_to_num(z_q, nan=0.0, posinf=0.0, neginf=0.0)

        c1 = z_s[: pconf.n_support].mean(dim=0, keepdim=True)  # member
        c0 = z_s[pconf.n_support :].mean(dim=0, keepdim=True)  # non-member
        protos = torch.cat([c0, c1], dim=0)  # class0, class1

        logits = -_sq_euclid(z_q, protos)
        nll = F.cross_entropy(logits, y_q_t)
        kl = (kl_s + kl_q) / 2.0
        loss = nll + (ib.beta * kl)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()

    # evaluation: use mean (mu) as Z~
    model.eval()
    with torch.no_grad():
        X_all_t = torch.from_numpy(X_all).float().to(device)
        Z_mu = model.forward_mean(X_all_t)

        _maybe_fail(Z_mu, "Z_mu (eval, before nan_to_num)")

        Z_mu = torch.nan_to_num(Z_mu, nan=0.0, posinf=0.0, neginf=0.0)

        # IMPORTANT: never index CUDA tensors with numpy arrays
        gt_idx_t = torch.from_numpy(gt_idx).long().to(device)
        eval_idx_t = torch.from_numpy(eval_idx.astype(np.int64)).long().to(device)

        Z_gt = Z_mu.index_select(0, gt_idx_t)
        y_gt_t = torch.from_numpy(y_gt).long().to(device)
        c1 = Z_gt[y_gt_t == 1].mean(dim=0, keepdim=True)
        c0 = Z_gt[y_gt_t == 0].mean(dim=0, keepdim=True)

        Z_ev = Z_mu.index_select(0, eval_idx_t)
        d0 = _sq_euclid(Z_ev, c0).squeeze(-1)
        d1 = _sq_euclid(Z_ev, c1).squeeze(-1)

        # paper score: delta = d(z~,c0) - d(z~,c1)
        delta_t = (d0 - d1)

        _maybe_fail(delta_t, "delta (eval, before cpu)")

        delta = delta_t.detach().cpu().numpy().astype(np.float64)
        delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    auc = float(roc_auc_score(y_ev.astype(int), delta))
    tpr05 = _tpr_at_fpr(y_ev.astype(int), delta, fpr_target=float((cfg or {}).get("fpr_target", 0.05)))

    metrics = {
        "auc": auc,
        "tpr@fpr0.05": tpr05,
        "n": int(len(y_ev)),
        "gt_pos": int(len(pos_idx)),
        "gt_neg": int(len(neg_idx)),
        "episodes": int(pconf.episodes),
        "n_support": int(pconf.n_support),
        "n_query": int(pconf.n_query),
        "normalize": str(norm_mode).lower().strip(),
        "ib_enabled": bool(ib.enabled),
        "ib_beta": float(ib.beta),
        "latent_dim": int(ib.latent_dim if ib.enabled else model.out_dim),
        "distance": "sqeuclid",
        "score": "delta=d(z~,c0)-d(z~,c1)",
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "protonet.pt")

    if write_predictions:
        rows = []
        for j, idx in enumerate(eval_idx.tolist()):
            rows.append({"id": ids[int(idx)], "label": int(y_all[int(idx)]), "score": float(delta[j])})
        write_jsonl(out_dir / "predictions.jsonl", rows)

    return metrics


def score_features_with_saved_protonet(
    *,
    reference_features_jsonl: str | Path,
    target_features_jsonl: str | Path,
    ground_truth_json: str | Path,
    classifier_dir: str | Path,
    cfg: dict,
    output_jsonl: str | Path | None = None,
    ids_filter: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Score arbitrary feature rows with a trained ProtoNet classifier.

    The trained encoder is loaded from ``classifier_dir/protonet.pt``. Class
    prototypes and normalization statistics are computed from the original
    reference features and the same ground-truth split used during baseline
    training. This is used by MitiShift to compute q(z_{s,e}) for calibration
    probing views without changing the detector family or retraining a new
    scorer.
    """

    classifier_dir = Path(classifier_dir)
    state_path = classifier_dir / "protonet.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing trained ProtoNet checkpoint: {state_path}")

    ref_ids, y_ref, X_ref = _read_features(Path(reference_features_jsonl))
    tgt_ids, y_tgt, X_tgt = _read_features(Path(target_features_jsonl))

    keep: set[str] | None = None
    if ids_filter is not None:
        keep = {str(x) for x in ids_filter}
        idx = [i for i, sid in enumerate(tgt_ids) if str(sid) in keep]
        tgt_ids = [tgt_ids[i] for i in idx]
        y_tgt = y_tgt[np.asarray(idx, dtype=np.int64)]
        X_tgt = X_tgt[np.asarray(idx, dtype=np.int64)]

    gt = _read_json(Path(ground_truth_json))
    pos_ids = [str(x) for x in gt.get("pos_ids", [])]
    neg_ids = [str(x) for x in gt.get("neg_ids", [])]
    ref_id2idx = {str(i): k for k, i in enumerate(ref_ids)}
    pos_idx = [ref_id2idx[i] for i in pos_ids if i in ref_id2idx]
    neg_idx = [ref_id2idx[i] for i in neg_ids if i in ref_id2idx]
    if len(pos_idx) < 1 or len(neg_idx) < 1:
        raise ValueError("Cannot build ProtoNet prototypes: missing GT pos/neg ids in reference features")
    gt_idx = np.asarray(pos_idx + neg_idx, dtype=np.int64)
    y_gt = y_ref[gt_idx]
    X_gt = X_ref[gt_idx]

    norm_mode = str((cfg or {}).get("normalize", "none"))
    norm_eps = float((cfg or {}).get("normalize_eps", 1e-6) or 1e-6)
    m = norm_mode.lower().strip()
    if m in ("", "none"):
        X_ref_norm = X_ref
        X_tgt_norm = X_tgt
    elif m == "zscore_gt":
        mu = X_gt.mean(axis=0, keepdims=True)
        sd = X_gt.std(axis=0, keepdims=True)
        sd = np.where(sd < norm_eps, 1.0, sd)
        X_ref_norm = (X_ref - mu) / sd
        X_tgt_norm = (X_tgt - mu) / sd
    elif m == "zscore_all":
        mu = X_ref.mean(axis=0, keepdims=True)
        sd = X_ref.std(axis=0, keepdims=True)
        sd = np.where(sd < norm_eps, 1.0, sd)
        X_ref_norm = (X_ref - mu) / sd
        X_tgt_norm = (X_tgt - mu) / sd
    elif m == "l2":
        def _l2(a: np.ndarray) -> np.ndarray:
            n = np.linalg.norm(a, axis=1, keepdims=True)
            n = np.where(n < 1e-12, 1.0, n)
            return a / n
        X_ref_norm = _l2(X_ref)
        X_tgt_norm = _l2(X_tgt)
    else:
        raise ValueError(f"Unknown classifier.normalize: {norm_mode}")

    X_ref_norm = np.nan_to_num(X_ref_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_tgt_norm = np.nan_to_num(X_tgt_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    ibcfg = (cfg or {}).get("ib", {}) or {}
    ib = IBHyper(
        enabled=bool(ibcfg.get("enabled", True)),
        beta=float(ibcfg.get("beta", 1e-3)),
        latent_dim=int(ibcfg.get("latent_dim", 256)),
    )
    hidden_dim = int((cfg or {}).get("hidden_dim", 512))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _Embedder(in_dim=int(X_ref_norm.shape[1]), hidden_dim=hidden_dim, ib=ib).to(device)
    state = torch.load(state_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        X_ref_t = torch.from_numpy(X_ref_norm).float().to(device)
        Z_ref = model.forward_mean(X_ref_t)
        Z_ref = torch.nan_to_num(Z_ref, nan=0.0, posinf=0.0, neginf=0.0)
        gt_idx_t = torch.from_numpy(gt_idx).long().to(device)
        y_gt_t = torch.from_numpy(y_gt).long().to(device)
        Z_gt = Z_ref.index_select(0, gt_idx_t)
        c1 = Z_gt[y_gt_t == 1].mean(dim=0, keepdim=True)
        c0 = Z_gt[y_gt_t == 0].mean(dim=0, keepdim=True)

        X_tgt_t = torch.from_numpy(X_tgt_norm).float().to(device)
        Z_tgt = model.forward_mean(X_tgt_t)
        Z_tgt = torch.nan_to_num(Z_tgt, nan=0.0, posinf=0.0, neginf=0.0)
        d0 = _sq_euclid(Z_tgt, c0).squeeze(-1)
        d1 = _sq_euclid(Z_tgt, c1).squeeze(-1)
        scores = (d0 - d1).detach().cpu().numpy().astype(np.float64)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    rows = [{"id": str(i), "label": int(l), "score": float(s)} for i, l, s in zip(tgt_ids, y_tgt, scores)]
    if output_jsonl is not None:
        output_path = Path(output_jsonl)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(output_path, rows)
    return rows
