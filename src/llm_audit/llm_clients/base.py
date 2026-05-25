from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Union


@dataclass
class GenerationConfig:
    """
    Unified generation config.

    Compatibility notes:
    - Some modules use `n_suffixes` (VeilProbe-style sampling).
    - Some clients use `n` (generic naming).
    We keep both and sync them.

    Fields:
      - max_new_tokens: number of new tokens to generate.
      - temperature / top_p: decoding params.
      - stop: optional stop sequences (client may ignore).
      - n / n_suffixes: number of completions per prompt.
    """
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0

    # Optional stop sequences. Most clients will ignore this if unsupported.
    stop: Optional[Union[str, Sequence[str]]] = None

    # Generic name (some code uses this)
    n: int = 1
    # VeilProbe naming (some code uses this)
    n_suffixes: Optional[int] = None

    def __post_init__(self) -> None:
        # Ensure both names are always available and consistent.
        if self.n_suffixes is None:
            self.n_suffixes = int(self.n)
        self.n = int(self.n_suffixes)


class BaseLLMClient(Protocol):
    """
    Canonical minimal client interface used throughout the repo.

    Notes:
    - `generate()` is the minimal required API (single prompt).
    - Some clients additionally implement `generate_batch()` for faster sampling.
      Do NOT assume `generate_batch` exists unless you check (see helpers below),
      or you type-annotate with `BatchLLMClient`.
    """

    def generate(self, prompt: str, cfg: GenerationConfig) -> List[str]:
        """Return a list of `cfg.n`/`cfg.n_suffixes` generated suffix strings."""
        ...


class BatchLLMClient(BaseLLMClient, Protocol):
    """
    Optional extended interface for clients that support micro-batched generation.
    """

    def generate_batch(self, prompts: List[str], cfg: GenerationConfig) -> List[List[str]]:
        """Return one list of suffix strings per prompt."""
        ...


def supports_generate_batch(client: BaseLLMClient) -> bool:
    """
    Runtime capability check for generate_batch().

    Important: Protocols do not add methods at runtime. Only the concrete client matters.
    """
    return hasattr(client, "generate_batch")


def generate_batch_fallback(client: BaseLLMClient, prompts: List[str], cfg: GenerationConfig) -> List[List[str]]:
    """
    Safe helper: use generate_batch() if available, otherwise fall back to per-prompt generate().

    This is useful in mitishift calibration code to avoid hard crashes when the client
    does not implement generate_batch.
    """
    if supports_generate_batch(client):
        # type: ignore[attr-defined]
        return client.generate_batch(prompts, cfg)  # List[List[str]]
    return [client.generate(p, cfg) for p in prompts]


# Backward-compatible alias (some code imports LLMClient)
LLMClient = BaseLLMClient
