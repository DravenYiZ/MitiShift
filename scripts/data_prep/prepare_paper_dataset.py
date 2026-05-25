#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TEXT_FIELDS = ("text", "input", "content", "excerpt", "snippet", "document", "passage", "abstract")
LABEL_FIELDS = ("label", "Label", "member", "is_member", "membership", "y")
ID_FIELDS = ("id", "ID", "_id", "uid", "index")


def _read_yaml(path: Path) -> Dict[str, Any]:
    try:
        from llm_audit.utils.config import load_config  # type: ignore

        cfg = load_config(path)
    except Exception:
        import yaml  # type: ignore

        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return cfg


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_json_safe(row), ensure_ascii=False) + "\n")
            n += 1
    return n


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_json_safe(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _fingerprint(cfg: Dict[str, Any]) -> str:
    payload = {"run": cfg.get("run") or {}, "dataset": cfg.get("dataset") or {}, "export": cfg.get("export") or {}}
    blob = json.dumps(_json_safe(payload), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _as_list(value: Any, *, default: Sequence[str] = ()) -> List[str]:
    if isinstance(value, list):
        out = [str(x).strip() for x in value if str(x).strip()]
        return out or list(default)
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return list(default)


def _get_nested(row: Dict[str, Any], key: str) -> Any:
    cur: Any = row
    for part in str(key).split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
            continue
        if isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if idx < 0 or idx >= len(cur):
                return None
            cur = cur[idx]
            continue
        return None
    return cur


def _lower_keys(row: Dict[str, Any]) -> Dict[str, str]:
    return {str(k).lower(): str(k) for k in row.keys()}


def _get_case_insensitive(row: Dict[str, Any], keys: Sequence[str]) -> Any:
    lower = _lower_keys(row)
    for key in keys:
        if key in row and row.get(key) is not None:
            return row.get(key)
        actual = lower.get(str(key).lower())
        if actual is not None and row.get(actual) is not None:
            return row.get(actual)
    return None


def _coerce_label(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        iv = int(value)
        return iv if iv in (0, 1) else None
    s = str(value).strip().lower()
    if s in {"1", "true", "member", "seen", "training", "train", "positive", "pos"}:
        return 1
    if s in {"0", "false", "nonmember", "non-member", "unseen", "not_member", "negative", "neg"}:
        return 0
    try:
        iv = int(float(s))
        return iv if iv in (0, 1) else None
    except Exception:
        return None


def _normalize_length(value: Any) -> str:
    s = str(value or "").strip().lower()
    return {
        "64": "small",
        "128": "medium",
        "256": "large",
        "small": "small",
        "medium": "medium",
        "large": "large",
        "all": "all",
        "": "",
    }.get(s, s)


def _clean_text(text: Any, *, normalize_whitespace: bool, strip_text: bool, max_chars: Optional[int]) -> str:
    out = str(text or "").replace("\x00", " ")
    if normalize_whitespace:
        out = re.sub(r"\s+", " ", out)
    if strip_text:
        out = out.strip()
    if max_chars is not None and max_chars > 0:
        out = out[:max_chars].strip()
    return out


def _prefix_words(text: str, prefix_words: Optional[int]) -> str:
    if prefix_words is None or prefix_words <= 0:
        return text
    words = text.split()
    return " ".join(words[:prefix_words]).strip()


def _row_id(row: Dict[str, Any], idx: int, id_fields: Sequence[str], prefix: str) -> str:
    for field in id_fields:
        value = _get_nested(row, field)
        if value is not None and str(value).strip():
            return f"{prefix}:{value}"
    value = _get_case_insensitive(row, ID_FIELDS)
    if value is not None and str(value).strip():
        return f"{prefix}:{value}"
    return f"{prefix}:{idx}"


def _load_hf_split(cfg: Dict[str, Any]) -> Any:
    from datasets import load_dataset  # type: ignore

    run = cfg.get("run") or {}
    ds = cfg.get("dataset") or {}
    hf = ds.get("hf") or {}

    repo = str(hf.get("repo") or "").strip()
    if not repo:
        raise SystemExit("dataset.hf.repo is required")

    split = str(hf.get("split") or "").strip() or None
    config_name = str(hf.get("config_name") or hf.get("name") or "").strip() or None
    kwargs: Dict[str, Any] = {
        "cache_dir": run.get("cache_dir") or None,
        "trust_remote_code": bool(hf.get("trust_remote_code", False)),
    }
    if config_name:
        kwargs["name"] = config_name

    print(f"[Load] repo={repo} split={split or '(auto)'} config={config_name or '(default)'}")
    if split:
        try:
            return load_dataset(repo, split=split, **kwargs)
        except Exception:
            pass

    ds_any = load_dataset(repo, **kwargs)
    if split:
        try:
            return ds_any[split]
        except Exception:
            pass
    try:
        keys = list(ds_any.keys())
    except Exception:
        return ds_any
    for key in ("train", "validation", "test"):
        if key in keys:
            return ds_any[key]
    return ds_any[keys[0]]


def _extract_decop_text(row: Dict[str, Any], hf: Dict[str, Any]) -> str:
    text_column = str(hf.get("text_column") or "").strip()
    if text_column:
        value = _get_nested(row, text_column)
        if value is not None:
            return str(value)

    answer_column = str(hf.get("answer_column") or "Answer").strip()
    answer = str(_get_case_insensitive(row, [answer_column]) or "A").strip().upper()
    letter = answer[0] if answer and answer[0] in "ABCD" else "A"
    value = _get_case_insensitive(row, [f"Example_{letter}", f"example_{letter}"])
    if value is None:
        value = _get_case_insensitive(row, ["Example_A", "example_a"])
    if value is None:
        value = _get_case_insensitive(row, TEXT_FIELDS)
    return str(value or "")


def _resolve_max_per_class(cfg: Dict[str, Any]) -> Optional[int]:
    ds = cfg.get("dataset") or {}
    hf = ds.get("hf") or {}
    export = cfg.get("export") or {}
    value = ds.get("max_per_class", hf.get("max_per_class", export.get("max_per_class")))
    if value in (None, "", False):
        return None
    cap = int(value)
    return cap if cap > 0 else None


def _split_and_cap(rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    run = cfg.get("run") or {}
    export = cfg.get("export") or {}
    seed = int(run.get("seed", 42) or 42)
    cap = _resolve_max_per_class(cfg)
    shuffle = bool(export.get("shuffle", cap is not None))

    members = [r for r in rows if int(r["label"]) == 1]
    nonmembers = [r for r in rows if int(r["label"]) == 0]
    if shuffle:
        rnd = random.Random(seed)
        rnd.shuffle(members)
        rnd.shuffle(nonmembers)
    if cap is not None:
        members = members[:cap]
        nonmembers = nonmembers[:cap]
    return members, nonmembers


def _build_decop_rows(cfg: Dict[str, Any], ds_split: Any, *, dataset_key: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    ds = cfg.get("dataset") or {}
    hf = ds.get("hf") or {}
    export = cfg.get("export") or {}

    label_column = str(hf.get("label_column") or "").strip()
    label_is_member = bool(hf.get("label_is_member", True))
    length_filter = _normalize_length(hf.get("length", ""))
    normalize_whitespace = bool(export.get("normalize_whitespace", True))
    strip_text = bool(export.get("strip_text", True))
    min_chars = int(export.get("min_chars", 1) or 1)
    preserve_source_fields = bool(export.get("preserve_source_fields", False))

    rows: List[Dict[str, Any]] = []
    stats = {"total": 0, "missing_label": 0, "length_filtered": 0, "missing_text": 0, "too_short": 0}
    for idx, row_any in enumerate(ds_split):
        stats["total"] += 1
        row = dict(row_any)

        if length_filter and length_filter != "all":
            raw_length = _get_case_insensitive(row, ["Length", "length"])
            if _normalize_length(raw_length) != length_filter:
                stats["length_filtered"] += 1
                continue

        raw_label = _get_nested(row, label_column) if label_column else _get_case_insensitive(row, LABEL_FIELDS)
        label = _coerce_label(raw_label)
        if label is None:
            stats["missing_label"] += 1
            continue
        if not label_is_member:
            label = 1 - int(label)

        text = _clean_text(
            _extract_decop_text(row, hf),
            normalize_whitespace=normalize_whitespace,
            strip_text=strip_text,
            max_chars=None,
        )
        if not text:
            stats["missing_text"] += 1
            continue
        if len(text) < min_chars:
            stats["too_short"] += 1
            continue

        out: Dict[str, Any] = {
            "id": _row_id(row, idx, _as_list(hf.get("id_fields"), default=ID_FIELDS), dataset_key),
            "text": text,
            "raw_text": text,
            "label": int(label),
        }
        if preserve_source_fields:
            for key in ("ID", "id", "Length", "length", "Answer", "label", "Label"):
                if key in row and key not in out:
                    out[key] = row[key]
        rows.append(out)
    return rows, stats


def _build_generic_rows(cfg: Dict[str, Any], ds_split: Any, *, dataset_key: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    ds = cfg.get("dataset") or {}
    hf = ds.get("hf") or {}
    export = cfg.get("export") or {}

    text_fields = _as_list(hf.get("text_fields"), default=_as_list(hf.get("text_field"), default=TEXT_FIELDS))
    id_fields = _as_list(hf.get("id_fields"), default=ID_FIELDS)
    label_field = str(hf.get("label_field") or "").strip()
    member_label = _coerce_label(hf.get("member_label", 1))
    if member_label is None:
        raise SystemExit("dataset.hf.member_label must be parseable as a binary label")

    normalize_whitespace = bool(export.get("normalize_whitespace", False))
    strip_text = bool(export.get("strip_text", True))
    min_chars = int(export.get("min_chars", 1) or 1)
    max_chars = hf.get("max_chars", None)
    max_chars = int(max_chars) if max_chars not in (None, "", False) else None
    prefix_words = hf.get("prefix_words", None)
    prefix_words = int(prefix_words) if prefix_words not in (None, "", False) else None
    min_words = hf.get("min_words", None)
    min_words = int(min_words) if min_words not in (None, "", False) else None
    dedup_by_text = bool(hf.get("dedup_by_text", False))
    preserve_source_fields = bool(export.get("preserve_source_fields", False))

    seen_texts: set[str] = set()
    rows: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "missing_label": 0,
        "missing_text": 0,
        "too_short": 0,
        "too_few_words": 0,
        "deduped": 0,
    }
    for idx, row_any in enumerate(ds_split):
        stats["total"] += 1
        row = dict(row_any)
        raw_label = _get_nested(row, label_field) if label_field else _get_case_insensitive(row, LABEL_FIELDS)
        label = _coerce_label(raw_label)
        if label is None:
            stats["missing_label"] += 1
            continue
        out_label = 1 if int(label) == int(member_label) else 0

        raw_text = None
        selected_field = None
        for field in text_fields:
            value = _get_nested(row, field)
            if isinstance(value, str) and value.strip():
                raw_text = value
                selected_field = field
                break
        if raw_text is None:
            stats["missing_text"] += 1
            continue

        full_text = _clean_text(
            raw_text,
            normalize_whitespace=normalize_whitespace,
            strip_text=strip_text,
            max_chars=None,
        )
        text = _prefix_words(full_text, prefix_words)
        text = _clean_text(text, normalize_whitespace=normalize_whitespace, strip_text=strip_text, max_chars=max_chars)
        if len(text) < min_chars:
            stats["too_short"] += 1
            continue
        if min_words is not None and len(text.split()) < min_words:
            stats["too_few_words"] += 1
            continue
        if dedup_by_text:
            norm = re.sub(r"\s+", " ", text).strip().lower()
            if norm in seen_texts:
                stats["deduped"] += 1
                continue
            seen_texts.add(norm)

        out: Dict[str, Any] = {
            "id": _row_id(row, idx, id_fields, dataset_key),
            "text": text,
            "raw_text": full_text,
            "label": int(out_label),
        }
        if selected_field:
            out["selected_field"] = selected_field
        if preserve_source_fields:
            for key in ("id", "ID", "_id", "title", "Title", "label", "Label", "length", "Length"):
                if key in row and key not in out:
                    value = row[key]
                    if value is None or isinstance(value, (str, int, float, bool)):
                        out[key] = value
        rows.append(out)
    return rows, stats


def prepare(cfg: Dict[str, Any], *, force: bool = False) -> None:
    ds = cfg.get("dataset") or {}
    paper_dataset = str(ds.get("paper_dataset") or ds.get("name") or "").lower()
    paper_dataset = paper_dataset.replace("-", "_")
    source = str(ds.get("source") or "local_only").strip().lower()
    if source != "local_only":
        raise SystemExit("paper dataset configs should use dataset.source=local_only")

    storage_dir = Path(str(ds.get("storage_dir") or "")).expanduser()
    if not str(storage_dir):
        raise SystemExit("dataset.storage_dir is required")
    storage_dir.mkdir(parents=True, exist_ok=True)

    members_path = storage_dir / "members.jsonl"
    nonmembers_path = storage_dir / "nonmembers.jsonl"
    meta_path = storage_dir / "dataset_meta.json"
    fp = _fingerprint(cfg)

    if not force and members_path.exists() and nonmembers_path.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fp:
                print(f"[OK] Dataset already prepared: {storage_dir} (fingerprint={fp})")
                return
        except Exception:
            pass

    ds_split = _load_hf_split(cfg)
    if "booktection" in paper_dataset:
        dataset_key = "booktection"
        rows, stats = _build_decop_rows(cfg, ds_split, dataset_key=dataset_key)
    elif "arxiv" in paper_dataset:
        dataset_key = "arxivtection"
        rows, stats = _build_decop_rows(cfg, ds_split, dataset_key=dataset_key)
    elif "bookmia" in paper_dataset:
        dataset_key = "bookmia"
        rows, stats = _build_generic_rows(cfg, ds_split, dataset_key=dataset_key)
    elif "wikimia" in paper_dataset:
        dataset_key = "wikimia"
        rows, stats = _build_generic_rows(cfg, ds_split, dataset_key=dataset_key)
    else:
        raise SystemExit(
            "dataset.paper_dataset must identify one of: booktection, arxivtection, bookmia, wikimia"
        )

    members, nonmembers = _split_and_cap(rows, cfg)
    if not members or not nonmembers:
        raise SystemExit(
            f"Prepared dataset is empty or one-sided: members={len(members)} nonmembers={len(nonmembers)}"
        )

    _write_jsonl(members_path, members)
    _write_jsonl(nonmembers_path, nonmembers)
    meta = {
        "fingerprint": fp,
        "paper_dataset": dataset_key,
        "members": len(members),
        "nonmembers": len(nonmembers),
        "stats": stats,
        "paper_alignment": (
            "Exports benchmark-provided member/non-training labels into the local members.jsonl/"
            "nonmembers.jsonl format. It does not synthesize Qwen-specific temporal splits."
        ),
        "config_snapshot": cfg,
    }
    meta_path.write_text(json.dumps(_json_safe(meta), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Write] {members_path} ({len(members)})")
    print(f"[Write] {nonmembers_path} ({len(nonmembers)})")
    print(f"[Write] {meta_path} (fingerprint={fp})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare one of the four paper benchmarks as local members.jsonl/nonmembers.jsonl files."
    )
    parser.add_argument("--config", required=True, help="Path to a config under configs/paper/dataset.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if dataset_meta.json has a matching fingerprint.")
    args = parser.parse_args()

    cfg = _read_yaml(Path(args.config))
    prepare(cfg, force=bool(args.force))


if __name__ == "__main__":
    main()
