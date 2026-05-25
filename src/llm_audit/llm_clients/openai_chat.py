from __future__ import annotations
import os
from typing import List
import requests
from .base import GenerationConfig

class OpenAIChatClient:
    def __init__(self, base_url: str, api_key_env: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        key = os.environ.get(api_key_env)
        if not key:
            raise EnvironmentError(f"Missing API key env var: {api_key_env}")
        self.api_key = key

    def generate(self, prompt: str, cfg: GenerationConfig) -> List[str]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "n": cfg.n,
            "max_tokens": cfg.max_new_tokens,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        j = r.json()
        return [c.get("message", {}).get("content", "") for c in j.get("choices", [])]
