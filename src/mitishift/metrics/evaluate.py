from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from mitishift.calibration.fpp import compute_fpp_table, discover_view_score_files


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except Exception as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(row, dict):
                yield row


def load_predictions(path: Path) -> Dict[str, np.ndarray]:
    labels: List[int] = []
    scores: List[float] = []
    ids: List[str] = []
    for row in read_jsonl(path):
        if "label" not in row or "score" not in row:
            continue
        ids.append(str(row.get("id", len(ids))))
        labels.append(int(row["label"]))
        scores.append(float(row["score"]))
    if not labels:
        raise ValueError(f"No usable prediction rows in {path}")
    return {"ids": np.asarray(ids), "labels": np.asarray(labels, dtype=np.int64), "scores": np.asarray(scores, dtype=np.float64)}


def auc_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    scores = scores.astype(float)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC requires at least one positive and one negative sample.")

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < order.size:
        j = i + 1
        while j < order.size and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j

    rank_sum_pos = float(np.sum(ranks[labels == 1]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    labels = labels.astype(int)
    scores = scores.astype(float)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("TPR@FPR requires at least one positive and one negative sample.")

    best = 0.0
    for threshold in np.unique(scores)[::-1]:
        pred = scores >= threshold
        fp = int(np.sum(pred & (labels == 0)))
        tp = int(np.sum(pred & (labels == 1)))
        fpr = fp / float(n_neg)
        if fpr <= float(fpr_target):
            best = max(best, tp / float(n_pos))
    return float(best)


def evaluate_predictions(path: Path, fpr_target: float) -> Dict[str, Any]:
    data = load_predictions(path)
    labels = data["labels"]
    scores = data["scores"]
    return {
        "path": str(path),
        "n": int(labels.size),
        "auc": auc_binary(labels, scores),
        f"tpr@fpr{fpr_target:g}": tpr_at_fpr(labels, scores, fpr_target),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AUC, TPR@FPR, and optional FPP diagnostics.")
    parser.add_argument("--predictions", required=True, type=Path, help="Baseline prediction JSONL with id, label, score.")
    parser.add_argument("--corrected-predictions", type=Path, default=None, help="Corrected prediction JSONL.")
    parser.add_argument("--fpr-target", type=float, default=0.05)
    parser.add_argument("--baseline-scores", type=Path, default=None, help="Original-format scores for FPP.")
    parser.add_argument("--view-score-dir", type=Path, default=None, help="Candidate probing-view score files for FPP.")
    parser.add_argument("--known-nontraining-ids", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out: Dict[str, Any] = {
        "baseline": evaluate_predictions(args.predictions, fpr_target=float(args.fpr_target)),
    }
    if args.corrected_predictions is not None and args.corrected_predictions.exists():
        out["corrected"] = evaluate_predictions(args.corrected_predictions, fpr_target=float(args.fpr_target))
    if args.baseline_scores is not None and args.view_score_dir is not None:
        out["fpp"] = compute_fpp_table(
            baseline_scores_path=args.baseline_scores,
            view_score_files=discover_view_score_files(args.view_score_dir),
            known_nontraining_ids_path=args.known_nontraining_ids,
            top_k=3,
        )

    text = json.dumps(out, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
