# src/llm_audit/veilprobe/perturbation/perturb.py
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from llm_audit.llm_clients.hf_client import HFCausalClient
from llm_audit.utils.seed import set_seed

from .stopwords import get_stopwords
from .synonyms import choose_mlm_candidate, get_masklm_suggester, pick_synonym
from .token_importance import WordScore, aggregate_to_words, compute_token_saliency


def _parse_gamma(gamma: float) -> float:
    """
    VeilProbe paper uses gamma=10 to denote Top-10% important words.
    For backward compatibility:
      - if 0 < gamma <= 1: treat as fraction
      - if 1 < gamma <= 100: treat as percentage
    """
    g = float(gamma)
    if g <= 0:
        return 0.0
    if g <= 1.0:
        return g
    if g <= 100.0:
        return g / 100.0
    return min(1.0, g / 100.0)




def _resolve_masklm_top_k(cfg: Dict[str, Any]) -> int:
    """Resolve MLM candidate pool size from config.

    Priority:
      1) masklm_top_k
      2) synonym_top_k
      3) default 15
    """
    for key in ("masklm_top_k", "synonym_top_k"):
        v = cfg.get(key, None)
        if v is None:
            continue
        try:
            k = int(v)
            if k > 0:
                return k
        except Exception:
            pass
    return 15


def _avg_word_scores(
    text: str,
    proxies: List[HFCausalClient],
    cfg: Dict[str, Any],
    max_len: int,
) -> List[WordScore]:
    """
    Compute word-level importance by averaging token-importance across proxies.

    IMPORTANT:
    - Must pass `cfg` into compute_token_saliency() so OT params in YAML (ot_num_beams, ipot_max_iter, etc.) take effect.
    """
    per_proxy: List[List[WordScore]] = []
    for p in proxies:
        # New API (paper-aligned): compute_token_saliency(client, text, cfg=..., max_len=...)
        # Backward compatible fallback if old signature doesn't accept cfg=
        try:
            sal, offsets = compute_token_saliency(p, text, cfg=cfg, max_len=max_len)
        except TypeError:
            sal, offsets = compute_token_saliency(p, text, max_len=max_len)

        per_proxy.append(aggregate_to_words(text, sal, offsets))

    # Align by (start,end,word)
    spans = {}
    for ws in per_proxy:
        for w in ws:
            spans[(w.start, w.end, w.word)] = 0.0

    # Average scores
    out: List[WordScore] = []
    for (s, e, wtxt) in spans.keys():
        vals = []
        for ws in per_proxy:
            v = 0.0
            for w in ws:
                if w.start == s and w.end == e:
                    v = float(w.score)
                    break
            vals.append(v)
        out.append(WordScore(wtxt, s, e, float(sum(vals) / max(1, len(vals)))))

    out.sort(key=lambda x: (-x.score, x.start, x.end, x.word))
    return out


def _infer_run_seed(cfg: Dict[str, Any]) -> int:
    """Infer a stable run seed for deterministic synonym choice.

    Priority:
    1) cfg['syn_seed'] if provided (explicit)
    2) environment PYTHONHASHSEED (we set this in set_seed(seed) at run start)
    3) 0
    """
    if cfg is not None:
        v = cfg.get("syn_seed", None)
        if v is not None:
            try:
                return int(v)
            except Exception:
                pass
    env = os.environ.get("PYTHONHASHSEED", None)
    if env is not None:
        try:
            return int(env)
        except Exception:
            return 0
    return 0


def _stable_sample_id(text: str, row_id: Optional[str] = None) -> str:
    """Stable identifier used to drive deterministic per-sample synonym choices."""
    if row_id is not None and str(row_id).strip() != "":
        return str(row_id)
    # Fall back to text hash (deterministic across runs for identical inputs).
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()



def _pick_mlm_replacements_batch(
    *,
    text: str,
    selected: List[WordScore],
    suggester: Any,
    topk: int,
    require_pos_match: bool,
    forbid_trigger_tokens: bool,
) -> Dict[Tuple[int, int, str], str]:
    """Batched context-MLM replacement for selected words.

    Keeps the same VeilProbe-style context-aware replacement objective while
    avoiding one BERT forward per selected word.
    """
    if suggester is None or not selected or not hasattr(suggester, "suggest_batch"):
        return {}
    items = [
        {"context": text, "target_word": w.word, "span": (w.start, w.end)}
        for w in selected
    ]
    try:
        cand_lists = suggester.suggest_batch(items, topk=int(topk))
    except Exception:
        return {}

    out: Dict[Tuple[int, int, str], str] = {}
    for w, cands in zip(selected, cand_lists):
        repl = choose_mlm_candidate(
            word=w.word,
            cands=cands,
            require_pos_match=require_pos_match,
            forbid_trigger_tokens=forbid_trigger_tokens,
        )
        if repl is None or repl.strip() == "" or repl.lower() == str(w.word).lower():
            continue
        if w.word and w.word[0].isupper():
            repl = repl.capitalize()
        out[(int(w.start), int(w.end), str(w.word))] = repl
    return out


def perturb_text_multi(
    text: str,
    proxy_clients: List[HFCausalClient],
    cfg: Dict[str, Any],
    *,
    row_id: Optional[str] = None,
    suggester: Any = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    gamma = _parse_gamma(float(cfg.get("gamma", 10)))
    _mc_raw = cfg.get("max_changes", 6)

    max_changes = None  # None => no explicit cap (paper-aligned option)
    if _mc_raw is not None:
        try:
            max_changes = int(_mc_raw)
        except Exception:
            max_changes = 6
        if max_changes <= 0:
            max_changes = None

    min_word_len = int(cfg.get("min_word_len", 4))
    stop = get_stopwords(str(cfg.get("stopwords_lang", "en")))
    strategy = str(cfg.get("synonym_strategy", "wordnet"))
    max_len = int(cfg.get("max_len", 256))
    masklm_top_k = _resolve_masklm_top_k(cfg)

    if not proxy_clients:
        raise ValueError("proxy_clients is empty")

    # IMPORTANT: pass cfg so OT params are honored
    words = _avg_word_scores(text, proxy_clients, cfg=cfg, max_len=max_len)

    # filter candidates
    # VeilProbe-aligned safety filters: avoid perturbing proper names / acronyms by default.
    # These replacements often create entity/time/source shortcuts rather than local perturbations.
    skip_titlecase = bool(cfg.get("masklm_skip_titlecase", False))
    skip_allcaps = bool(cfg.get("masklm_skip_allcaps", False))

    def _candidate_ok(ws: WordScore) -> bool:
        wtxt = str(ws.word or "")
        if len(wtxt) < min_word_len:
            return False
        if wtxt.lower() in stop:
            return False
        if skip_allcaps and len(wtxt) > 1 and wtxt.isupper():
            return False
        if skip_titlecase and wtxt[:1].isupper() and not wtxt.isupper():
            return False
        return True

    cands = [w for w in words if _candidate_ok(w)]
    if len(cands) == 0 or gamma <= 0.0:
        return text, []

    k = max(1, int(round(len(cands) * gamma)))
    if max_changes is not None:
        k = min(k, max_changes)
    k = min(k, len(cands))

    # optional shared MLM suggester (for context-aware MLM strategies)
    if suggester is None and strategy.lower() in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"}:
        suggester = get_masklm_suggester(
            model_name=str(cfg.get("masklm_model", "bert-base-uncased")),
            device=str(cfg.get("masklm_device", cfg.get("proxy_device", "auto"))),
            batch_size=int(cfg.get("masklm_batch_size", 32)),
            cache_size=int(cfg.get("masklm_cache_size", 200000)),
            silent=bool(cfg.get("masklm_silent", True)),
        )

    # Deterministic WordNet synonym selection (per sample/span/word).
    run_seed = _infer_run_seed(cfg)
    sid = _stable_sample_id(text, row_id=row_id)

    out = text
    changes: List[Dict[str, Any]] = []

    # apply replacements from right-to-left to keep offsets valid
    selected = sorted(cands[:k], key=lambda x: x.start, reverse=True)
    strat_l = strategy.lower().strip()
    mlm_batch_repls: Dict[Tuple[int, int, str], str] = {}
    if strat_l in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"}:
        # Main speed-up: one batched BERT MLM pass per sample instead of one
        # MLM forward per selected word.
        mlm_batch_repls = _pick_mlm_replacements_batch(
            text=text,
            selected=selected,
            suggester=suggester,
            topk=masklm_top_k,
            require_pos_match=bool(cfg.get("masklm_require_pos_match", True)),
            forbid_trigger_tokens=bool(cfg.get("masklm_forbid_trigger_tokens", True)),
        )

    for w in selected:
        key = (int(w.start), int(w.end), str(w.word))
        if strat_l in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"} and key in mlm_batch_repls:
            repl = mlm_batch_repls[key]
        else:
            repl = pick_synonym(
                w.word,
                context=out,
                strategy=strategy,
                suggester=suggester,
                span=(w.start, w.end),
                topk=masklm_top_k if strat_l in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"} else 15,
                stable_seed=run_seed if strat_l == "wordnet" else None,
                stable_id=sid if strat_l == "wordnet" else None,
                stable_salt="wordnet",
                require_pos_match=bool(cfg.get("masklm_require_pos_match", True)),
                forbid_trigger_tokens=bool(cfg.get("masklm_forbid_trigger_tokens", True)),
            )
        if repl is None or repl.strip() == "" or repl.lower() == w.word.lower():
            continue

        # preserve capitalization
        if w.word and w.word[0].isupper():
            repl = repl.capitalize()

        out = out[: w.start] + repl + out[w.end :]
        changes.append({"from": w.word, "to": repl, "start": w.start, "end": w.end, "score": float(w.score)})

    return out, changes


def perturb_text(text: str, proxy: HFCausalClient, cfg: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """Backward-compatible single-proxy API."""
    return perturb_text_multi(text, [proxy], cfg)


def perturb_batch(
    rows: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    proxy_clients: List[HFCausalClient],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    out = []
    strategy = str((cfg or {}).get("synonym_strategy", "wordnet")).strip().lower()
    suggester = None
    if strategy in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"}:
        suggester = get_masklm_suggester(
            model_name=str(cfg.get("masklm_model", "bert-base-uncased")),
            device=str(cfg.get("masklm_device", cfg.get("proxy_device", "auto"))),
            batch_size=int(cfg.get("masklm_batch_size", 32)),
            cache_size=int(cfg.get("masklm_cache_size", 200000)),
            silent=bool(cfg.get("masklm_silent", True)),
        )
    for r in tqdm(rows, desc="perturb"):
        pert, ch = perturb_text_multi(
            str(r["text"]),
            proxy_clients,
            cfg,
            row_id=str(r.get("id", "")),
            suggester=suggester,
        )
        out.append({**r, "perturbed_text": pert, "changes": ch})
    return out
