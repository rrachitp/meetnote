"""Minimal chat clients for Ollama, OpenAI(-compatible) and Anthropic over plain HTTP (httpx, no SDKs).

Every client exposes ``complete(system, user) -> str``. :func:`complete_json` asks for JSON and parses it
robustly (code fences and chatter around the object are tolerated).
"""
from __future__ import annotations

import json
import os
import re

import httpx

PROVIDERS = {
    "offline": "Offline (built-in, no model)",
    "ollama": "Ollama (local, private)",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openai_compat": "OpenAI-compatible (LM Studio, llama.cpp, vLLM, Groq...)",
}
DEFAULT_MODELS = {"ollama": "qwen2.5:7b", "openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5",
                  "openai_compat": "local-model"}


class LLMError(RuntimeError):
    pass


class _Base:
    def __init__(self, provider: str, model: str = "", base_url: str = "", api_key: str = "",
                 temperature: float = 0.2, timeout: float = 300.0):
        self.provider = provider
        self.model = model or DEFAULT_MODELS.get(provider, "")
        self.base_url, self.api_key, self.temperature = base_url, api_key, temperature
        self.timeout = httpx.Timeout(timeout, connect=10.0)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        try:
            r = httpx.post(url, json=body, headers=headers or {}, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach {url}: {e}") from e
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - network
        raise NotImplementedError


class OllamaClient(_Base):
    def complete(self, system, user):
        url = (self.base_url or "http://localhost:11434").rstrip("/") + "/api/chat"
        body = {"model": self.model, "stream": False, "options": {"temperature": self.temperature, "num_ctx": 16384},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        return self._post(url, body).get("message", {}).get("content", "")


class OpenAIClient(_Base):
    default_url = "https://api.openai.com/v1"

    def complete(self, system, user):
        base = (self.base_url or self.default_url).rstrip("/")
        key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        data = self._post(base + "/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else {})
        return data["choices"][0]["message"].get("content") or ""


class OpenAICompatClient(OpenAIClient):
    default_url = "http://localhost:1234/v1"


class AnthropicClient(_Base):
    def complete(self, system, user):
        base = (self.base_url or "https://api.anthropic.com").rstrip("/")
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        body = {"model": self.model, "system": system, "max_tokens": 4096, "temperature": self.temperature,
                "messages": [{"role": "user", "content": user}]}
        data = self._post(base + "/v1/messages", body, {"x-api-key": key, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


def make_client(provider: str, model: str = "", base_url: str = "", api_key: str = "", temperature: float = 0.2):
    cls = {"ollama": OllamaClient, "openai": OpenAIClient, "anthropic": AnthropicClient,
           "openai_compat": OpenAICompatClient}.get(provider)
    return cls(provider, model, base_url, api_key, temperature) if cls else None


def extract_json(text: str):
    """Parse the first JSON object or array in ``text`` (handles ```json fences and surrounding prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        i = text.find(opener)
        j = text.rfind(closer)
        if i >= 0 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except ValueError:
                continue
    raise LLMError("The model did not return valid JSON")


def complete_json(client, system: str, user: str, retries: int = 1):
    last: Exception | None = None
    for _ in range(retries + 1):
        try:
            return extract_json(client.complete(system + "\nReply with JSON only.", user))
        except LLMError as e:
            last = e
    raise last  # type: ignore[misc]
