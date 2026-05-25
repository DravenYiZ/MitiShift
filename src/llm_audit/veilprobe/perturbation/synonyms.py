from __future__ import annotations

import gc
import hashlib
import logging
import random
import re
from collections import OrderedDict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nltk
from nltk.corpus import wordnet as wn

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers import logging as hf_logging

from llm_audit.utils.hf_device import prepare_inputs_for_hf_model


_WORDNET_READY = False
_POS_READY = False

# Cache MaskLMSuggester instances so repeated perturbation calls do not reload BERT.
# IMPORTANT: these cached objects can hold GPU memory. Call clear_masklm_suggester_cache()
# after Stage 3 / perturb+sampling finishes to move cached MLM models back to CPU and
# drop the global references.
_SUGGESTER_CACHE: Dict[Tuple[str, str, str, str], "MaskLMSuggester"] = {}

# Keep Transformers warnings from BERT MLM loading out of long tqdm logs. These
# warnings are expected for BertForMaskedLM and do not affect the experiment.
_TRANSFORMERS_LOGGERS = [
    "transformers.modeling_utils",
    "transformers.modeling_tf_utils",
    "transformers.generation.utils",
]


def _ensure_wordnet() -> None:
    global _WORDNET_READY
    if _WORDNET_READY:
        return
    try:
        wn.synsets("dog")
        _WORDNET_READY = True
        return
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        wn.synsets("dog")
        _WORDNET_READY = True


def _ensure_pos_tagger() -> None:
    global _POS_READY
    if _POS_READY:
        return
    candidates = [
        "averaged_perceptron_tagger_eng",
        "averaged_perceptron_tagger",
        "punkt",
    ]
    for pkg in candidates:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    _POS_READY = True


def wordnet_synonyms(word: str) -> List[str]:
    """Return WordNet synonyms in a deterministic order."""
    _ensure_wordnet()
    w0 = (word or "").strip().lower()
    if not w0:
        return []
    syns = set()
    for s in wn.synsets(w0):
        for l in s.lemmas():
            w = l.name().replace("_", " ").strip().lower()
            if w and w != w0:
                syns.add(w)
    return sorted(syns)


def _is_alpha_phrase(s: str) -> bool:
    s = (s or "").strip()
    if not s:
        return False
    parts = [p for p in s.split() if p]
    if not parts:
        return False
    return all(p.isalpha() for p in parts)


def _stable_choice(
    cands: List[str],
    *,
    stable_seed: int,
    stable_id: str,
    word: str,
    span: Optional[Tuple[int, int]],
    salt: str = "wordnet",
) -> str:
    if len(cands) == 1:
        return cands[0]

    s0, e0 = -1, -1
    if span is not None:
        try:
            s0, e0 = int(span[0]), int(span[1])
        except Exception:
            s0, e0 = -1, -1

    msg = f"{stable_seed}|{stable_id}|{salt}|{s0}|{e0}|{(word or '').strip().lower()}".encode("utf-8")
    h = hashlib.sha256(msg).digest()
    idx = int.from_bytes(h[:8], "big") % len(cands)
    return cands[idx]


_TRIGGER_PAT = re.compile(
    r"\b(?:question|answer|assistant|summary|summarize|reasoning|based on|can we conclude|can we infer)\b",
    re.I,
)


@lru_cache(maxsize=100_000)
def _coarse_pos_tag_cached(word_lc: str) -> str:
    try:
        _ensure_pos_tagger()
        tag = nltk.pos_tag([str(word_lc or "")])[0][1]
    except Exception:
        return "X"
    if tag.startswith("N"):
        return "N"
    if tag.startswith("V"):
        return "V"
    if tag.startswith("J"):
        return "ADJ"
    if tag.startswith("R"):
        return "ADV"
    return "X"


def _coarse_pos_tag(word: str) -> str:
    return _coarse_pos_tag_cached(str(word or "").strip().lower())


def _shape_compatible(src: str, cand: str) -> bool:
    s = str(src or "").strip()
    c = str(cand or "").strip()
    if not s or not c:
        return False
    if not c.isalpha():
        return False
    if len(c) < 2:
        return False
    # Avoid dramatic length jumps.
    if len(c) > max(2 * len(s), len(s) + 6):
        return False
    return True


def _resolve_device(device: str) -> str:
    d = str(device or "auto").strip().lower()
    if d in {"auto", "gpu"}:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if d.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return str(device or "cpu")


def _cuda_empty_cache() -> None:
    """Best-effort CUDA allocator cleanup."""
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass


class MaskLMSuggester:
    """Context-aware batched MLM suggester for VeilProbe-style replacement.

    Optimizations over the naive version:
    - batched BERT forward for all candidate masks in a sample
    - in-memory LRU cache keyed by masked sentence and target word
    - no softmax before top-k; logits ranking is equivalent and faster
    - optional suppression of expected Transformers model-loading warnings

    Memory note:
    - Instances are often held by the module-level _SUGGESTER_CACHE.
    - If the MLM is on CUDA, that cache keeps GPU memory alive even after Stage 3.
    - Call clear_masklm_suggester_cache() after perturb+sampling to release it.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = "auto",
        *,
        batch_size: int = 32,
        cache_size: int = 200_000,
        silent: bool = True,
    ) -> None:
        self.model_name = str(model_name)
        self.device = _resolve_device(device)
        self.batch_size = max(1, int(batch_size or 32))
        self.cache_size = max(0, int(cache_size or 0))
        self._cache: "OrderedDict[str, List[str]]" = OrderedDict()
        self._released = False

        # Suppress expected BERT MLM loading warnings.
        old_hf_verbosity = hf_logging.get_verbosity()
        old_levels = {name: logging.getLogger(name).level for name in _TRANSFORMERS_LOGGERS}
        try:
            if silent:
                hf_logging.set_verbosity_error()
                for name in _TRANSFORMERS_LOGGERS:
                    logging.getLogger(name).setLevel(logging.ERROR)
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        finally:
            if silent:
                hf_logging.set_verbosity(old_hf_verbosity)
                for name, level in old_levels.items():
                    logging.getLogger(name).setLevel(level)

        try:
            self.model.to(self.device)
        except Exception:
            self.device = "cpu"
            self.model.to("cpu")
        self.model.eval()

    def _assert_live(self) -> None:
        if self._released or getattr(self, "model", None) is None or getattr(self, "tok", None) is None:
            raise RuntimeError(
                "MaskLMSuggester has been released. Create a new one with "
                "get_masklm_suggester(...) before calling suggest/suggest_batch again."
            )

    def clear_local_cache(self) -> None:
        """Clear only the text-candidate LRU cache; keep the MLM loaded."""
        try:
            self._cache.clear()
        except Exception:
            pass

    def release(
        self,
        *,
        clear_local_cache: bool = True,
        delete_model: bool = True,
        empty_cuda_cache: bool = True,
    ) -> None:
        """Release resources held by this suggester.

        This is intentionally best-effort and safe to call multiple times.

        Parameters
        ----------
        clear_local_cache:
            Drop the OrderedDict storing MLM candidate lists.
        delete_model:
            If True, move model to CPU and delete model/tokenizer references so Python
            can reclaim both CUDA and host RAM once no external references remain.
            If False, only move the model to CPU and keep the object reusable.
        empty_cuda_cache:
            Call torch.cuda.empty_cache()/ipc_collect() after moving/deleting the model.
        """
        if clear_local_cache:
            self.clear_local_cache()

        model = getattr(self, "model", None)
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass

        self.device = "cpu"

        if delete_model:
            try:
                del self.model
            except Exception:
                pass
            try:
                del self.tok
            except Exception:
                pass
            self.model = None
            self.tok = None
            self._released = True
            self.device = "cpu"

        # Make Python drop unreachable tensor/module objects before clearing CUDA cache.
        try:
            gc.collect()
        except Exception:
            pass

        if empty_cuda_cache:
            _cuda_empty_cache()

    def _cache_get(self, key: str) -> Optional[List[str]]:
        if self.cache_size <= 0:
            return None
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
            return list(val)
        return None

    def _cache_put(self, key: str, val: List[str]) -> None:
        if self.cache_size <= 0:
            return
        self._cache[key] = list(val)
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _make_masked(self, context: str, target_word: str, span: Optional[Tuple[int, int]]) -> Optional[str]:
        self._assert_live()
        if not context or not target_word:
            return None
        mask_token = self.tok.mask_token
        if not mask_token:
            return None
        ctx = str(context)
        tgt = str(target_word)
        if span is not None:
            try:
                s, e = int(span[0]), int(span[1])
                if 0 <= s < e <= len(ctx):
                    return ctx[:s] + mask_token + ctx[e:]
            except Exception:
                pass
        idx = ctx.lower().find(tgt.lower())
        if idx < 0:
            return None
        return ctx[:idx] + mask_token + ctx[idx + len(tgt) :]

    @torch.inference_mode()
    def suggest_batch(
        self,
        items: Sequence[Dict[str, Any]],
        *,
        topk: int = 20,
    ) -> List[List[str]]:
        """Return top-k MLM candidates for many target spans.

        Each item requires: context, target_word, span(optional).
        Output aligns with input order.
        """
        self._assert_live()
        n = len(items)
        results: List[List[str]] = [[] for _ in range(n)]
        if n == 0:
            return results

        prepared: List[Tuple[int, str, str, str]] = []  # input idx, cache key, masked, target_word
        k_req = max(10, int(topk or 20))
        for i, obj in enumerate(items):
            ctx = str(obj.get("context", ""))
            tgt = str(obj.get("target_word", ""))
            span = obj.get("span", None)
            masked = self._make_masked(ctx, tgt, span)
            if masked is None:
                continue
            key = hashlib.sha1(f"{masked}\0{tgt.lower()}\0{k_req}".encode("utf-8")).hexdigest()
            cached = self._cache_get(key)
            if cached is not None:
                results[i] = cached
                continue
            prepared.append((i, key, masked, tgt))

        if not prepared:
            return results

        base_device = torch.device(self.device if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        for start in range(0, len(prepared), self.batch_size):
            chunk = prepared[start : start + self.batch_size]
            masked_texts = [x[2] for x in chunk]
            targets = [x[3] for x in chunk]
            enc = self.tok(masked_texts, return_tensors="pt", padding=True, truncation=True)
            inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=base_device)
            logits = self.model(**inputs).logits
            input_ids = inputs["input_ids"]
            mask_positions = (input_ids == self.tok.mask_token_id).nonzero(as_tuple=False)

            # Map row -> first mask position.
            row_to_mask: Dict[int, int] = {}
            for row, col in mask_positions.tolist():
                row_to_mask.setdefault(int(row), int(col))

            for j, (orig_i, key, _masked, tgt) in enumerate(chunk):
                if j not in row_to_mask:
                    self._cache_put(key, [])
                    continue
                pos = int(row_to_mask[j])
                vals = logits[j, pos]
                top = torch.topk(vals, k=min(k_req * 3, int(vals.shape[-1])))
                toks: List[str] = []
                seen = set()
                tgt_l = tgt.lower()
                for idx in top.indices.tolist():
                    t = self.tok.decode([int(idx)]).strip()
                    tl = t.lower()
                    if not t or tl in seen:
                        continue
                    seen.add(tl)
                    if tl == tgt_l:
                        continue
                    if not t.isalpha():
                        continue
                    toks.append(t)
                    if len(toks) >= k_req:
                        break
                results[orig_i] = toks
                self._cache_put(key, toks)

            # Drop large batch tensors promptly before the next chunk.
            try:
                del enc, inputs, logits, input_ids, mask_positions
            except Exception:
                pass
        return results

    @torch.inference_mode()
    def suggest(
        self,
        context: str,
        target_word: str,
        topk: int = 20,
        span: Optional[Tuple[int, int]] = None,
    ) -> List[str]:
        self._assert_live()
        return self.suggest_batch(
            [{"context": context, "target_word": target_word, "span": span}],
            topk=int(topk),
        )[0]


def get_masklm_suggester(
    model_name: str = "bert-base-uncased",
    device: str = "auto",
    *,
    batch_size: int = 32,
    cache_size: int = 200_000,
    silent: bool = True,
) -> MaskLMSuggester:
    dev = _resolve_device(device)
    key = (str(model_name), str(dev), str(int(batch_size or 32)), str(int(cache_size or 0)))
    obj = _SUGGESTER_CACHE.get(key)
    if obj is None or getattr(obj, "_released", False):
        obj = MaskLMSuggester(
            model_name=model_name,
            device=dev,
            batch_size=int(batch_size or 32),
            cache_size=int(cache_size or 0),
            silent=bool(silent),
        )
        _SUGGESTER_CACHE[key] = obj
    return obj


def clear_masklm_suggester_cache(
    *,
    move_to_cpu: bool = True,
    delete_models: bool = True,
    clear_pos_cache: bool = False,
    empty_cuda_cache: bool = True,
) -> int:
    """Release all globally cached MaskLMSuggester objects.

    Call this after Stage 3 / perturb+sampling, especially when masklm_device is
    `auto` or `cuda:*`. Without this, the module-level _SUGGESTER_CACHE can keep
    BertForMaskedLM alive on GPU and cause later mapper/mitishift stages to OOM.

    Parameters
    ----------
    move_to_cpu:
        Move each cached MLM model to CPU before dropping references. Kept for API
        clarity; currently release() always attempts this when a model exists.
    delete_models:
        Delete model/tokenizer references from each suggester. This is the most
        aggressive cleanup and is recommended at Stage 3 boundary.
    clear_pos_cache:
        Also clear the POS-tag lru_cache. Usually not necessary; leave False to
        keep WordNet/MLM replacement filtering fast in later calls.
    empty_cuda_cache:
        Call torch.cuda.empty_cache()/ipc_collect() after cleanup.

    Returns
    -------
    int
        Number of cached suggesters released.
    """
    # move_to_cpu is intentionally retained in the signature for readability and
    # possible future less-aggressive cleanup modes. release() performs the move.
    _ = move_to_cpu

    n = len(_SUGGESTER_CACHE)
    objs = list(_SUGGESTER_CACHE.values())
    _SUGGESTER_CACHE.clear()

    for obj in objs:
        try:
            obj.release(
                clear_local_cache=True,
                delete_model=bool(delete_models),
                empty_cuda_cache=False,
            )
        except Exception:
            # Cleanup must never break the main experiment. Drop references and continue.
            pass

    if clear_pos_cache:
        try:
            _coarse_pos_tag_cached.cache_clear()
        except Exception:
            pass

    try:
        gc.collect()
    except Exception:
        pass

    if empty_cuda_cache:
        _cuda_empty_cache()

    return n


def pick_synonym(
    word: str,
    context: str,
    strategy: str,
    masklm: Any = None,
    suggester: Any = None,
    span: Optional[Tuple[int, int]] = None,
    topk: int = 15,
    *,
    stable_seed: Optional[int] = None,
    stable_id: Optional[str] = None,
    stable_salt: str = "syn",
    require_pos_match: bool = True,
    forbid_trigger_tokens: bool = True,
) -> Optional[str]:
    """Pick a replacement candidate.

    Strategies:
    - wordnet: legacy baseline
    - masklm/mlm/context_mlm/veilprobe_mlm: context-aware MLM replacement
    """
    w = (word or "").strip()
    ctx = "" if context is None else str(context)
    strat = (strategy or "").strip().lower()

    if strat == "wordnet":
        cands = [x for x in wordnet_synonyms(w) if _is_alpha_phrase(x)]
        if not cands:
            return None
        if stable_seed is not None and stable_id is not None:
            return _stable_choice(
                cands,
                stable_seed=int(stable_seed),
                stable_id=str(stable_id),
                word=w,
                span=span,
                salt=str(stable_salt),
            )
        return random.choice(cands)

    if strat in {"masklm", "mlm", "context_mlm", "veilprobe_mlm"}:
        mlm = suggester if suggester is not None else masklm
        if mlm is None:
            mlm = get_masklm_suggester()

        if hasattr(mlm, "suggest") and callable(getattr(mlm, "suggest")):
            cands = mlm.suggest(ctx, w, topk=int(topk), span=span)
        elif callable(mlm):
            try:
                cands = mlm(context=ctx, target_word=w, topk=int(topk), span=span)
            except TypeError:
                cands = mlm(ctx, w, int(topk))
        else:
            cands = []

        return choose_mlm_candidate(
            word=w,
            cands=cands,
            require_pos_match=require_pos_match,
            forbid_trigger_tokens=forbid_trigger_tokens,
        )

    return None


def choose_mlm_candidate(
    *,
    word: str,
    cands: Sequence[str],
    require_pos_match: bool = True,
    forbid_trigger_tokens: bool = True,
) -> Optional[str]:
    """Filter MLM candidates and return the first acceptable replacement."""
    w = (word or "").strip()
    if not cands:
        return None
    src_pos = _coarse_pos_tag(w) if require_pos_match else "X"
    for cand in cands:
        c = str(cand or "").strip()
        if not _shape_compatible(w, c):
            continue
        if forbid_trigger_tokens and _TRIGGER_PAT.search(c):
            continue
        if require_pos_match:
            cand_pos = _coarse_pos_tag(c)
            if src_pos != "X" and cand_pos != "X" and cand_pos != src_pos:
                continue
        return c
    return None
