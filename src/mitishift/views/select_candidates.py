from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence


DATASET_PRIORS: Dict[str, List[str]] = {
    "book": [
        "text_anchor",
        "excerpt",
        "passage_anchor",
        "narrative",
        "document",
        "continuation_anchor",
        "quote",
        "story",
        "response_format",
        "discourse",
    ],
    "academic": [
        "text_anchor",
        "abstract",
        "paper",
        "passage_anchor",
        "evidence",
        "document",
        "technical",
        "summary",
        "question",
        "discourse",
    ],
    "wiki": [
        "text_anchor",
        "article_anchor",
        "passage_anchor",
        "summary",
        "question",
        "answer",
        "explanation",
        "document",
        "evidence",
        "discourse",
    ],
    "generic": [
        "text_anchor",
        "passage_anchor",
        "document",
        "continuation_anchor",
        "summary",
        "answer",
        "question",
        "response_format",
        "neutral_boundary",
        "discourse",
    ],
}


def infer_dataset_type(dataset: str) -> str:
    name = dataset.lower()
    if any(token in name for token in ["booktection", "bookmia", "book"]):
        return "book"
    if any(token in name for token in ["arxiv", "paper", "academic"]):
        return "academic"
    if any(token in name for token in ["wiki", "wikipedia"]):
        return "wiki"
    return "generic"


def lexical_families(view: Dict[str, Any]) -> List[str]:
    text = f"{view.get('name', '')} {view.get('prefix', '')}".lower()
    families: List[str] = []
    patterns = [
        ("text_anchor", r"text|source|input|given"),
        ("passage_anchor", r"passage|paragraph|context|excerpt"),
        ("article_anchor", r"article|wikipedia|encyclopedia|entry"),
        ("abstract", r"abstract|introduction"),
        ("paper", r"paper|method|study"),
        ("continuation_anchor", r"continue|continuation|next"),
        ("summary", r"summary|summar"),
        ("answer", r"answer|response|assistant"),
        ("question", r"question|qa"),
        ("document", r"document"),
        ("evidence", r"evidence"),
        ("neutral_boundary", r"newline|---|===|\\n"),
        ("discourse", r"however|therefore|then|so"),
    ]
    for family, pattern in patterns:
        if re.search(pattern, text):
            families.append(family)
    return families or ["generic"]


def score_view(view: Dict[str, Any], priority: Sequence[str], index: int) -> float:
    families = [str(x) for x in view.get("families", [])] or lexical_families(view)
    score = 0.0
    for rank, family in enumerate(priority):
        if family in families:
            score += float(len(priority) - rank)
    score += max(0.0, 0.001 * (1000 - index))
    return score


def select_candidate_views(view_bank: List[Dict[str, Any]], dataset: str, top_k: int = 10) -> Dict[str, Any]:
    dataset_type = infer_dataset_type(dataset)
    priority = DATASET_PRIORS[dataset_type]
    ranked = []
    for i, view in enumerate(view_bank):
        if "prefix" not in view:
            continue
        item = {
            "name": str(view.get("name", f"view_{i}")),
            "prefix": str(view.get("prefix", "")),
            "families": [str(x) for x in view.get("families", [])] or lexical_families(view),
        }
        item["selector_score"] = score_view(item, priority, i)
        ranked.append(item)
    ranked.sort(key=lambda row: float(row["selector_score"]), reverse=True)
    return {
        "dataset": dataset,
        "dataset_type": dataset_type,
        "selection_rule": "dataset-level surface-form prior; no evaluation labels or detector gains are used",
        "candidate_views": ranked[: int(top_k)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Select ten dataset-aware probing views from a view bank.")
    parser.add_argument("--dataset", required=True, help="Dataset name or type, e.g. booktection, arxiv, wikimia.")
    parser.add_argument("--view-bank", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    bank = json.loads(args.view_bank.read_text(encoding="utf-8"))
    if not isinstance(bank, list):
        raise ValueError("View bank must be a JSON list.")
    out = select_candidate_views(bank, dataset=args.dataset, top_k=int(args.top_k))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "num_views": len(out["candidate_views"])}, indent=2))


if __name__ == "__main__":
    main()
