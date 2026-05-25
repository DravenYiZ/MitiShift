from __future__ import annotations

import gc
import hashlib
import json
import math
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from difflib import SequenceMatcher

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_audit.utils.jsonl import read_jsonl, write_jsonl


@dataclass
class DPDLLMFeatureConfig:
    """Reference-LM feature extractor for a DPDLLM-style generated-text auditor.

    The default `full_generated_text` mode is the MitiShift baseline mode: it keeps
    all black-box observable generated-text evidence rather than pre-filtering
    post-trained endpoint behavior.  This mirrors the VeilProbe baseline
    principle: the frozen auditor sees the endpoint's full observable response,
    and MitiShift later identifies which view-stable directions are harmful by
    TrainNeg false-positive pressure.

    `official_style` remains available as a strict probability-only ablation.
    """

    reference_model_name: str = "gpt2"
    cache_dir: Optional[str] = None
    device: str = "cuda"
    dtype: str = "float16"
    max_length: int = 512
    batch_size: int = 8
    # Main MitiShift baseline: score target generated postscript with the DPDLLM
    # reference model both with and without the prefix context.  The strict
    # official-style ablation should set this to false.
    include_prompt_context: bool = True
    # Main MitiShift baseline: preserve generated-text style/format statistics as
    # legitimate black-box endpoint behavior.  Harmful shift is diagnosed and
    # corrected by MitiShift, not filtered at baseline construction time.
    include_text_stats: bool = True
    include_overlap_features: bool = True
    include_probability_features: bool = True
    # full_generated_text: probability + prompt-conditioned probability + text
    # stats + generated-vs-candidate postscript overlap. official_style: strict
    # probability-only DPDLLM ablation. summary_stats: legacy compatibility.
    mode: str = "full_generated_text"
    aggregate: str = "mean_std_min_max"  # one of mean, mean_std, mean_std_min_max
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True


FEATURE_CACHE_VERSION = "dpdllm_features_v4_fixed_feature_schema"

# Fixed feature block dimensions. Keep every helper below schema-stable even
# for empty strings, very short generations, or missing postscript fields.
SUMMARY_LOGP_DIM = 16
MINTOPK_DIM = 4
MINSUBSTR_DIM = 4
PROB_STATS_DIM = 3
OFFICIAL_EXTRA_DIM = 5
OFFICIAL_STYLE_DIM = SUMMARY_LOGP_DIM + MINTOPK_DIM + MINSUBSTR_DIM + PROB_STATS_DIM + OFFICIAL_EXTRA_DIM
PROMPT_CONDITION_DELTA_DIM = 3
TEXT_STATS_DIM = 15
OVERLAP_STATS_DIM = 19


def _cfg_from_dict(d: Mapping[str, Any] | None) -> DPDLLMFeatureConfig:
    d = dict(d or {})
    known = {f.name for f in DPDLLMFeatureConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    return DPDLLMFeatureConfig(**{k: v for k, v in d.items() if k in known})


def _torch_dtype(dtype: str) -> Optional[torch.dtype]:
    d = str(dtype or "").lower().strip()
    if d in {"float16", "fp16", "half"}:
        return torch.float16
    if d in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if d in {"float32", "fp32"}:
        return torch.float32
    return None


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file_prefix(path: Path, prefix_bytes: int = 1_048_576) -> str:
    h = hashlib.sha256()
    if not path.exists():
        return "missing"
    with path.open("rb") as f:
        h.update(f.read(int(prefix_bytes)))
    return h.hexdigest()


def _reference_fingerprint(reference_model_name: str) -> Dict[str, Any]:
    p = Path(str(reference_model_name))
    if p.exists():
        meta = p / "reference_finetune_meta.json"
        cfg = p / "config.json"
        return {
            "kind": "local_checkpoint",
            "path": str(p),
            "meta_sha256": _sha256_file_prefix(meta) if meta.exists() else "missing",
            "config_sha256": _sha256_file_prefix(cfg) if cfg.exists() else "missing",
        }
    return {"kind": "hf_model", "name": str(reference_model_name)}


def _pairs_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        payload = {
            "id": str(r.get("id")),
            "label": int(r.get("label", 0)),
            "text": str(r.get("text", r.get("prompt", "")) or ""),
            "prompt": str(r.get("prompt", r.get("text", "")) or ""),
            "postscript": str(r.get("postscript", "") or ""),
            "suffixes": [str(x) for x in (r.get("suffixes", []) or [])],
        }
        h.update(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n\0\n")
    return h.hexdigest()


def _feature_signature(fcfg: DPDLLMFeatureConfig, pairs_hash: str) -> Dict[str, Any]:
    d = asdict(fcfg)
    d["cache_version"] = FEATURE_CACHE_VERSION
    d["pairs_sha256"] = pairs_hash
    d["reference_fingerprint"] = _reference_fingerprint(fcfg.reference_model_name)
    return d


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


def _quantile(a: np.ndarray, q: float) -> float:
    if a.size == 0:
        return 0.0
    return float(np.quantile(a.astype(np.float64), q))


def _word_tokens(text: str) -> List[str]:
    import re
    return re.findall(r"[A-Za-z0-9]+", str(text or "").lower())


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1))


def _ngram_prf(gen_tokens: Sequence[str], ref_tokens: Sequence[str], n: int) -> Tuple[float, float, float]:
    cg = _ngram_counts(gen_tokens, n)
    cr = _ngram_counts(ref_tokens, n)
    if not cg or not cr:
        return 0.0, 0.0, 0.0
    overlap = sum((cg & cr).values())
    prec = float(overlap) / float(max(1, sum(cg.values())))
    rec = float(overlap) / float(max(1, sum(cr.values())))
    f1 = (2.0 * prec * rec / (prec + rec + 1e-12)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _token_lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    # Keep this bounded; generated suffixes are usually short, but long
    # reasoning outputs can make quadratic DP expensive.
    a = list(a[:512])
    b = list(b[:512])
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return int(prev[-1])


def _overlap_stats(generated: str, reference_postscript: str) -> List[float]:
    """Black-box overlap evidence between generated and true postscript.

    The returned vector is intentionally schema-stable.  Empty generations,
    empty postscripts, or very short texts must still return OVERLAP_STATS_DIM
    values so that suffixes from the same row can always be stacked.
    """
    g = _word_tokens(generated)
    r = _word_tokens(reference_postscript)

    g_len = float(len(g))
    r_len = float(len(r))
    len_ratio = g_len / float(max(1, len(r)))
    feats: List[float] = [g_len, r_len, len_ratio]

    # n-gram precision/recall/F1 for n=1..4.  _ngram_prf already returns zeros
    # when either side has no valid n-grams, which keeps the dimension fixed.
    for n in [1, 2, 3, 4]:
        feats.extend(list(_ngram_prf(g, r, n)))

    lcs = _token_lcs_len(g, r) if g and r else 0
    feats.extend([
        float(lcs) / float(max(1, len(g))),
        float(lcs) / float(max(1, len(r))),
    ])

    prefix_match = 0
    for x, y in zip(g, r):
        if x == y:
            prefix_match += 1
        else:
            break
    feats.append(float(prefix_match) / float(max(1, min(len(g), len(r)))))

    # Character-level longest common substring ratio via SequenceMatcher.  This
    # is robust for copied fragments that tokenizer/word normalization may miss.
    ref_char_len = len(str(reference_postscript or "")[:4096])
    if generated and reference_postscript:
        sm = SequenceMatcher(None, str(generated or "")[:4096], str(reference_postscript or "")[:4096], autojunk=True)
        m = sm.find_longest_match(0, len(sm.a), 0, len(sm.b))
        char_lcs_ratio = float(m.size) / float(max(1, ref_char_len))
    else:
        char_lcs_ratio = 0.0
    feats.append(char_lcs_ratio)

    if len(feats) != OVERLAP_STATS_DIM:
        raise RuntimeError(f"overlap feature schema bug: got {len(feats)}, expected {OVERLAP_STATS_DIM}")
    return [float(x) if math.isfinite(float(x)) else 0.0 for x in feats]


def _text_stats(text: str) -> List[float]:
    t = text or ""
    n = max(1, len(t))
    words = t.split()
    return [
        float(len(t)),
        float(len(words)),
        float(t.count("\n")),
        float(t.count(".")),
        float(t.count(",")),
        float(t.count(":")),
        float(t.count(";")),
        float(t.count("?")),
        float(t.count("!")),
        float(sum(ch.isdigit() for ch in t)) / n,
        float(sum(ch.isupper() for ch in t)) / n,
        float(t.lower().count("assistant")),
        float(t.lower().count("answer")),
        float(t.lower().count("therefore")),
        float(t.lower().count("because")),
    ]


def _summarize_token_logps(logps: np.ndarray) -> List[float]:
    if logps.size == 0:
        return [0.0] * 16
    lp = logps.astype(np.float64)
    nll = -lp
    half = max(1, lp.size // 2)
    return [
        float(lp.size),
        float(lp.sum()),
        float(lp.mean()),
        float(lp.std()),
        float(lp.min()),
        float(lp.max()),
        _quantile(lp, 0.10),
        _quantile(lp, 0.25),
        _quantile(lp, 0.50),
        _quantile(lp, 0.75),
        _quantile(lp, 0.90),
        float(nll.mean()),
        float(math.exp(min(50.0, nll.mean()))),
        float(lp[:half].mean()),
        float(lp[half:].mean()) if lp.size > 1 else float(lp.mean()),
        float(lp[-1]),
    ]


def _min_topk_stats(logps: np.ndarray) -> List[float]:
    if logps.size == 0:
        return [0.0] * 4
    lp = np.sort(logps.astype(np.float64))  # most negative first = lowest probability tokens
    out = []
    for frac in [0.05, 0.10, 0.20, 0.50]:
        k = max(1, int(math.ceil(lp.size * frac)))
        out.append(float(lp[:k].mean()))
    return out


def _min_substr_stats(logps: np.ndarray) -> List[float]:
    if logps.size == 0:
        return [0.0] * 4
    lp = logps.astype(np.float64)
    out = []
    for w in [5, 10, 20, 50]:
        ww = min(int(w), int(lp.size))
        if ww <= 0:
            out.append(0.0)
            continue
        if lp.size <= ww:
            out.append(float(lp.mean()))
        else:
            csum = np.concatenate([[0.0], np.cumsum(lp)])
            means = (csum[ww:] - csum[:-ww]) / float(ww)
            out.append(float(means.min()))
    return out


def _official_style_features(logps: np.ndarray, lower_logps: np.ndarray, text: str) -> List[float]:
    lp = np.asarray(logps, dtype=np.float64)
    lower = np.asarray(lower_logps, dtype=np.float64)
    base = _summarize_token_logps(lp)
    mintopk = _min_topk_stats(lp)
    minsubstr = _min_substr_stats(lp)
    if lp.size:
        probs = np.exp(np.clip(lp, -50.0, 0.0))
        prob_stats = [float(probs.max()), float(probs.mean()), float(probs.min())]
        nll = -lp
        ppl = float(math.exp(min(50.0, float(nll.mean()))))
    else:
        prob_stats = [0.0, 0.0, 0.0]
        ppl = 0.0
    if lower.size:
        lower_ppl = float(math.exp(min(50.0, float((-lower).mean()))))
    else:
        lower_ppl = 0.0
    raw = str(text or "").encode("utf-8", errors="ignore")
    raw_len = max(1, len(raw))
    zlib_len = len(zlib.compress(raw)) if raw else 0
    extra = [
        ppl,
        lower_ppl,
        float(lower_ppl / (ppl + 1e-12)) if ppl > 0 else 0.0,
        float(zlib_len),
        float(zlib_len / raw_len),
    ]
    return base + mintopk + minsubstr + prob_stats + extra


class ReferenceLMFeatureExtractor:
    def __init__(self, cfg: DPDLLMFeatureConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.reference_model_name,
            cache_dir=cfg.cache_dir,
            trust_remote_code=bool(cfg.trust_remote_code),
            use_fast=bool(cfg.use_fast_tokenizer),
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        kwargs: Dict[str, Any] = {
            "cache_dir": cfg.cache_dir,
            "trust_remote_code": bool(cfg.trust_remote_code),
            "low_cpu_mem_usage": True,
        }
        td = _torch_dtype(cfg.dtype)
        if td is not None and self.device.type == "cuda":
            kwargs["torch_dtype"] = td
        self.model = AutoModelForCausalLM.from_pretrained(cfg.reference_model_name, **kwargs)
        self.model.to(self.device)
        self.model.eval()

    def release(self) -> None:
        try:
            self.model.to("cpu")
        except Exception:
            pass
        try:
            del self.model
            del self.tokenizer
        except Exception:
            pass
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

    @torch.no_grad()
    def _suffix_logps(self, prompt: str, suffix: str) -> np.ndarray:
        suffix = str(suffix or "")
        if not suffix.strip():
            return np.zeros((0,), dtype=np.float32)

        max_len = int(self.cfg.max_length)
        suffix_ids = self.tokenizer(str(suffix), add_special_tokens=False)["input_ids"]
        if not suffix_ids:
            return np.zeros((0,), dtype=np.float32)

        if self.cfg.include_prompt_context and str(prompt or "").strip():
            prompt_ids = self.tokenizer(str(prompt), add_special_tokens=False)["input_ids"]
            if len(suffix_ids) >= max_len:
                suffix_ids = suffix_ids[:max_len]
                prompt_ids = []
            else:
                keep_prompt = max(0, max_len - len(suffix_ids))
                prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
            full_ids = prompt_ids + suffix_ids
            prompt_len = len(prompt_ids)
        else:
            prompt_ids = []
            full_ids = suffix_ids[:max_len]
            prompt_len = 0

        if len(full_ids) < 2:
            return np.zeros((0,), dtype=np.float32)

        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        attn = torch.ones_like(input_ids, dtype=torch.long, device=self.device)

        out = self.model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits[:, :-1, :].float()
        labels = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)[0]

        if prompt_len > 0:
            start = max(0, prompt_len - 1)
            end = min(start + len(suffix_ids), int(log_probs.shape[0]))
        else:
            start = 0
            end = int(log_probs.shape[0])
        lp = log_probs[start:end].detach().cpu().numpy().astype(np.float32)
        return np.nan_to_num(lp, nan=0.0, posinf=0.0, neginf=0.0)

    def _logps_with_context_flag(self, prompt: str, suffix: str, include_context: bool) -> np.ndarray:
        old_context = self.cfg.include_prompt_context
        self.cfg.include_prompt_context = bool(include_context)
        try:
            return self._suffix_logps(prompt if include_context else "", suffix)
        finally:
            self.cfg.include_prompt_context = old_context


    def _expected_suffix_feature_dim(self) -> int:
        mode = str(self.cfg.mode or "full_generated_text").lower().strip()
        if mode in {"official", "official_style", "strict", "strict_dpdllm", "dpdllm"}:
            return OFFICIAL_STYLE_DIM
        if mode in {"full", "full_generated_text", "all", "all_features", "mitishift_full"}:
            dim = 0
            if self.cfg.include_probability_features:
                dim += OFFICIAL_STYLE_DIM
                if self.cfg.include_prompt_context:
                    dim += OFFICIAL_STYLE_DIM + PROMPT_CONDITION_DELTA_DIM
            if self.cfg.include_text_stats:
                dim += TEXT_STATS_DIM
            if self.cfg.include_overlap_features:
                dim += OVERLAP_STATS_DIM
            return dim
        if mode in {"summary", "summary_stats", "legacy"}:
            return SUMMARY_LOGP_DIM + (TEXT_STATS_DIM if self.cfg.include_text_stats else 0)
        raise ValueError(f"Unsupported DPDLLM feature mode: {self.cfg.mode}")

    def suffix_feature(self, prompt: str, suffix: str, true_postscript: str = "") -> np.ndarray:
        mode = str(self.cfg.mode or "full_generated_text").lower().strip()
        suffix_s = str(suffix or "")
        feats: List[float] = []

        if mode in {"official", "official_style", "strict", "strict_dpdllm", "dpdllm"}:
            # Strict probability-only DPDLLM ablation.  This intentionally avoids
            # prompt-conditioned scoring, overlap, and text/style statistics.
            lp = self._logps_with_context_flag("", suffix_s, False)
            lower_lp = self._logps_with_context_flag("", suffix_s.lower(), False)
            feats.extend(_official_style_features(lp, lower_lp, suffix_s))
        elif mode in {"full", "full_generated_text", "all", "all_features", "mitishift_full"}:
            if self.cfg.include_probability_features:
                # Standalone generated-postscript probability evidence.
                uncond_lp = self._logps_with_context_flag("", suffix_s, False)
                lower_lp = self._logps_with_context_flag("", suffix_s.lower(), False)
                feats.extend(_official_style_features(uncond_lp, lower_lp, suffix_s))
                # Prompt-conditioned evidence P(generated postscript | prefix),
                # capturing the actual DPDLLM prefix-to-postscript setting.
                if self.cfg.include_prompt_context:
                    cond_lp = self._logps_with_context_flag(prompt, suffix_s, True)
                    feats.extend(_official_style_features(cond_lp, lower_lp, suffix_s))
                    # Small comparative block: how much the audit prefix changes
                    # reference-LM scoring of the target generation.
                    u_mean = float(uncond_lp.mean()) if uncond_lp.size else 0.0
                    c_mean = float(cond_lp.mean()) if cond_lp.size else 0.0
                    u_nll = float((-uncond_lp).mean()) if uncond_lp.size else 0.0
                    c_nll = float((-cond_lp).mean()) if cond_lp.size else 0.0
                    feats.extend([
                        c_mean - u_mean,
                        c_nll - u_nll,
                        float(math.exp(min(50.0, c_nll))) - float(math.exp(min(50.0, u_nll))),
                    ])
            if self.cfg.include_text_stats:
                feats.extend(_text_stats(suffix_s))
            if self.cfg.include_overlap_features:
                feats.extend(_overlap_stats(suffix_s, str(true_postscript or "")))
        elif mode in {"summary", "summary_stats", "legacy"}:
            lp = self._logps_with_context_flag(prompt, suffix_s, bool(self.cfg.include_prompt_context))
            feats.extend(_summarize_token_logps(lp))
            if self.cfg.include_text_stats:
                feats.extend(_text_stats(suffix_s))
        else:
            raise ValueError(f"Unsupported DPDLLM feature mode: {self.cfg.mode}")

        expected_dim = self._expected_suffix_feature_dim()
        if len(feats) != expected_dim:
            raise RuntimeError(
                f"DPDLLM suffix feature dimension mismatch for mode={self.cfg.mode}: "
                f"got {len(feats)}, expected {expected_dim}. "
                "This indicates a feature-block schema bug rather than a data issue."
            )
        return np.asarray(feats, dtype=np.float32)

    def row_feature(self, prompt: str, suffixes: Sequence[str], true_postscript: str = "") -> np.ndarray:
        if not suffixes:
            suffixes = [""]
        mats = [self.suffix_feature(prompt, s, true_postscript=true_postscript) for s in suffixes]
        dims = {int(m.shape[0]) for m in mats}
        if len(dims) != 1:
            raise RuntimeError(f"DPDLLM suffix feature dimensions are not stable within row: {sorted(dims)}")
        M = np.stack(mats, axis=0).astype(np.float32)
        agg = str(self.cfg.aggregate or "mean_std_min_max").lower().strip()
        parts = [M.mean(axis=0)]
        if agg in {"mean_std", "mean_std_min_max"}:
            parts.append(M.std(axis=0))
        if agg == "mean_std_min_max":
            parts.append(M.min(axis=0))
            parts.append(M.max(axis=0))
        parts.append(np.asarray([float(len(suffixes))], dtype=np.float32))
        z = np.concatenate(parts, axis=0).astype(np.float32)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _cache_valid(meta_path: Path, *, signature_hash: str) -> bool:
    if not meta_path.exists():
        return False
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return old.get("feature_signature_hash") == signature_hash and old.get("cache_version") == FEATURE_CACHE_VERSION


def build_dpdllm_features(
    *,
    pairs_jsonl: str | Path,
    out_features_jsonl: str | Path,
    cfg: Mapping[str, Any] | DPDLLMFeatureConfig | None,
    force: bool = False,
) -> Dict[str, Any]:
    pairs_jsonl = Path(pairs_jsonl)
    out_features_jsonl = Path(out_features_jsonl)
    out_features_jsonl.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_features_jsonl.parent / "features_meta.json"

    if isinstance(cfg, DPDLLMFeatureConfig):
        fcfg = cfg
    else:
        fcfg = _cfg_from_dict(cfg)

    rows = list(read_jsonl(pairs_jsonl))
    pairs_hash = _pairs_fingerprint(rows)
    signature = _feature_signature(fcfg, pairs_hash)
    signature_hash = _sha256_json(signature)

    if out_features_jsonl.exists() and _cache_valid(meta_path, signature_hash=signature_hash) and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    extractor = ReferenceLMFeatureExtractor(fcfg)
    rows_out: List[Dict[str, Any]] = []
    dim = None
    try:
        for r in tqdm(rows, desc="dpdllm-features"):
            rid = str(r.get("id"))
            label = int(r.get("label", 0))
            # For strict DPDLLM mode include_prompt_context=false, so prompt is
            # ignored by the scorer.  It is still passed for ablation modes.
            prompt = str(r.get("text", r.get("prompt", "")) or "")
            true_postscript = str(r.get("postscript", "") or "")
            suffixes = r.get("suffixes", []) or []
            if isinstance(suffixes, str):
                suffixes = [suffixes]
            z = extractor.row_feature(prompt, [str(s) for s in suffixes], true_postscript=true_postscript)
            if dim is None:
                dim = int(z.shape[0])
            elif int(z.shape[0]) != int(dim):
                raise RuntimeError(f"Feature dim changed for id={rid}: {z.shape[0]} != {dim}")
            rows_out.append({"id": rid, "label": label, "z": z.astype(float).tolist()})
    finally:
        extractor.release()

    write_jsonl(out_features_jsonl, rows_out)
    meta = {
        "type": "dpdllm_reference_lm_features",
        "cache_version": FEATURE_CACHE_VERSION,
        "pairs_jsonl": str(pairs_jsonl),
        "out_features_jsonl": str(out_features_jsonl),
        "feature_dim": int(dim or 0),
        "num_rows": int(len(rows_out)),
        "feature_signature_hash": signature_hash,
        "feature_signature": signature,
        "pairs_sha256": pairs_hash,
        "reference_model_name": fcfg.reference_model_name,
        "reference_model_is_finetuned": Path(str(fcfg.reference_model_name)).exists(),
        "mode": str(fcfg.mode),
        "include_prompt_context": bool(fcfg.include_prompt_context),
        "include_text_stats": bool(fcfg.include_text_stats),
        "include_overlap_features": bool(fcfg.include_overlap_features),
        "include_probability_features": bool(fcfg.include_probability_features),
        "aggregate": str(fcfg.aggregate),
        "black_box_target": True,
        "uses_target_logits": False,
        "uses_reference_lm_probabilities": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
