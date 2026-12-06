"""Provider implementations, exponential backoff with jitter, and fallback routing."""

from __future__ import annotations

import base64
import mimetypes
import random
import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse

import httpx

from med_assistant.config import Settings
from med_assistant.domain.schemas import ProviderUnavailableError
from med_assistant.providers.base import LLMProvider, VisionProvider
from med_assistant.providers.cache import ResponseCache
from med_assistant.telemetry import TokenUsage, get_logger

T = TypeVar("T")
logger = get_logger(__name__)


def retry_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay_s: float = 0.5,
    retryable_exceptions: tuple[type[Exception], ...] = (httpx.HTTPError, TimeoutError),
) -> T:
    """Execute fn with exponential backoff and random jitter."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except retryable_exceptions as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            delay = base_delay_s * (2**attempt) + random.uniform(0.0, 0.25)
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


_RESOLVED_GROQ_MODEL: str | None = None
_OLLAMA_REACHABLE: bool | None = None


def _is_ollama_running(base_url: str) -> bool:
    """Fast 150ms TCP check cached per process so offline runs never spam timeouts."""
    global _OLLAMA_REACHABLE  # noqa: PLW0603
    if _OLLAMA_REACHABLE is not None:
        return _OLLAMA_REACHABLE
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=0.15):
            _OLLAMA_REACHABLE = True
    except OSError:
        _OLLAMA_REACHABLE = False
    return _OLLAMA_REACHABLE


class GroqLLMProvider:
    """Free-tier Groq OpenAI-compatible chat completions adapter with live model discovery."""

    name = "groq"

    def __init__(self, api_key: str, model: str, timeout_s: float = 20.0, max_retries: int = 2) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def _discover_active_groq_model(self) -> str | None:
        """Query Groq /openai/v1/models to find an active free-tier text model if configured model is retired."""
        try:
            resp = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=8.0,
            )
            if resp.status_code != 200:
                return None
            available = [
                str(m.get("id", ""))
                for m in resp.json().get("data", [])
                if m.get("id")
                and not any(
                    skip in str(m.get("id", "")).lower()
                    for skip in ("whisper", "tts", "guard", "playai", "orpheus", "embed")
                )
            ]
            if not available:
                return None
            # Prefer GPT-OSS or Llama/Qwen versatile reasoning models
            preferred_Substrings = ("gpt-oss-120b", "gpt-oss", "llama-3", "llama-4", "qwen", "deepseek", "gemma")
            for sub in preferred_Substrings:
                for mid in available:
                    if sub in mid.lower():
                        return mid
            return available[0]
        except httpx.HTTPError:
            return None

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, TokenUsage]:
        global _RESOLVED_GROQ_MODEL  # noqa: PLW0603
        candidates: list[str] = []
        for m in [_RESOLVED_GROQ_MODEL, self.model, "openai/gpt-oss-120b", "openai/gpt-oss-20b"]:
            if m and m not in candidates:
                candidates.append(m)

        def _post_chat(candidate_model: str) -> httpx.Response:
            return httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": candidate_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=self.timeout_s,
            )

        def _call() -> tuple[str, TokenUsage]:
            global _RESOLVED_GROQ_MODEL  # noqa: PLW0603
            last_resp: httpx.Response | None = None
            for candidate_model in candidates:
                resp = _post_chat(candidate_model)
                if resp.status_code in {400, 404}:
                    last_resp = resp
                    continue
                resp.raise_for_status()
                _RESOLVED_GROQ_MODEL = candidate_model
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage_raw = data.get("usage", {})
                return text, TokenUsage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                    completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                    total_tokens=int(usage_raw.get("total_tokens", 0)),
                )

            # All static model names returned 400/404 -> auto-discover from Groq /v1/models!
            discovered = self._discover_active_groq_model()
            if discovered and discovered not in candidates:
                resp = _post_chat(discovered)
                resp.raise_for_status()
                _RESOLVED_GROQ_MODEL = discovered
                logger.info("Auto-selected active Groq model: %s", discovered)
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage_raw = data.get("usage", {})
                return text, TokenUsage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                    completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                    total_tokens=int(usage_raw.get("total_tokens", 0)),
                )

            assert last_resp is not None
            last_resp.raise_for_status()
            raise ProviderUnavailableError("Groq completion failed.")

        return retry_with_backoff(_call, max_retries=self.max_retries)


class GeminiProvider:
    """Free-tier Google Gemini Flash REST adapter for text and vision."""

    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 20.0, max_retries: int = 3) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def _endpoint(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, TokenUsage]:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        return self._post_generate(payload)

    def analyze_image(self, image_path: str, prompt: str) -> tuple[str, TokenUsage]:
        path = Path(image_path)
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.2},
        }
        return self._post_generate(payload)

    def _post_generate(self, payload: dict) -> tuple[str, TokenUsage]:
        def _call() -> tuple[str, TokenUsage]:
            resp = httpx.post(self._endpoint(), json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise ProviderUnavailableError("Gemini returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
            meta = data.get("usageMetadata", {})
            usage = TokenUsage(
                prompt_tokens=int(meta.get("promptTokenCount", 0)),
                completion_tokens=int(meta.get("candidatesTokenCount", 0)),
                total_tokens=int(meta.get("totalTokenCount", 0)),
            )
            return text, usage

        return retry_with_backoff(_call, max_retries=self.max_retries)


class OllamaProvider:
    """Local Ollama REST adapter for text and vision fallback."""

    name = "ollama"

    def __init__(
        self,
        base_url: str,
        text_model: str,
        vision_model: str,
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.text_model = text_model
        self.vision_model = vision_model
        self.timeout_s = timeout_s

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, TokenUsage]:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.text_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        prompt_t = int(data.get("prompt_eval_count", 0))
        comp_t = int(data.get("eval_count", 0))
        return text, TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=prompt_t + comp_t,
        )

    def analyze_image(self, image_path: str, prompt: str) -> tuple[str, TokenUsage]:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.vision_model,
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                "stream": False,
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        prompt_t = int(data.get("prompt_eval_count", 0))
        comp_t = int(data.get("eval_count", 0))
        return text, TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=prompt_t + comp_t,
        )


class DeterministicFallbackProvider:
    """Offline rule-based fallback provider when hosted/Ollama models are unavailable."""

    name = "deterministic_fallback"

    def generate_text(self, system_prompt: str, user_prompt: str) -> tuple[str, TokenUsage]:
        # Estimate lightweight synthetic token count for telemetry fairness
        approx_prompt = max(1, len((system_prompt + user_prompt).split()))
        summary = (
            "Educational synthesis generated via deterministic local fallback "
            "(no hosted API key or local Ollama server required). "
            f"Context analyzed: {user_prompt[:300].strip()}"
        )
        approx_comp = max(1, len(summary.split()))
        return summary, TokenUsage(
            prompt_tokens=approx_prompt,
            completion_tokens=approx_comp,
            total_tokens=approx_prompt + approx_comp,
        )


class ProviderFactory:
    """Builds ordered provider fallback chains with disk caching."""

    def __init__(self, settings: Settings, cache: ResponseCache | None = None) -> None:
        self.settings = settings
        self.cache = cache or ResponseCache(settings.cache_dir, enabled=settings.use_cache)
        self._ollama_unreachable = False

    def get_llm_chain(self) -> list[LLMProvider]:
        chain: list[LLMProvider] = []
        if not self.settings.prefer_local:
            if self.settings.groq_api_key and self.settings.groq_api_key.get_secret_value():
                chain.append(
                    GroqLLMProvider(
                        api_key=self.settings.groq_api_key.get_secret_value(),
                        model=self.settings.groq_model,
                        timeout_s=self.settings.request_timeout_s,
                        max_retries=self.settings.max_retries,
                    )
                )
            if self.settings.gemini_api_key and self.settings.gemini_api_key.get_secret_value():
                chain.append(
                    GeminiProvider(
                        api_key=self.settings.gemini_api_key.get_secret_value(),
                        model=self.settings.gemini_model,
                        timeout_s=self.settings.request_timeout_s,
                        max_retries=self.settings.max_retries,
                    )
                )
        if not self._ollama_unreachable and _is_ollama_running(self.settings.ollama_base_url):
            chain.append(
                OllamaProvider(
                    base_url=self.settings.ollama_base_url,
                    text_model=self.settings.ollama_text_model,
                    vision_model=self.settings.ollama_vision_model,
                    timeout_s=min(self.settings.request_timeout_s, 3.0),
                )
            )
        chain.append(DeterministicFallbackProvider())
        return chain

    def get_vision_chain(self) -> list[VisionProvider]:
        chain: list[VisionProvider] = []
        if not self.settings.prefer_local:
            if self.settings.gemini_api_key and self.settings.gemini_api_key.get_secret_value():
                chain.append(
                    GeminiProvider(
                        api_key=self.settings.gemini_api_key.get_secret_value(),
                        model=self.settings.gemini_model,
                        timeout_s=self.settings.request_timeout_s,
                        max_retries=self.settings.max_retries,
                    )
                )
        if not self._ollama_unreachable and _is_ollama_running(self.settings.ollama_base_url):
            chain.append(
                OllamaProvider(
                    base_url=self.settings.ollama_base_url,
                    text_model=self.settings.ollama_text_model,
                    vision_model=self.settings.ollama_vision_model,
                    timeout_s=min(self.settings.request_timeout_s, 5.0),
                )
            )
        return chain

    def generate_text_with_fallback(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, TokenUsage, str]:
        """Try cache, then ordered LLM providers, returning (text, usage, provider_name)."""
        cache_payload = {
            "system": system_prompt,
            "user": user_prompt,
            "prefer_local": self.settings.prefer_local,
        }
        cached = self.cache.get("llm_text", cache_payload)
        if cached is not None and cached.get("provider") != "deterministic_fallback":
            return (
                cached["text"],
                TokenUsage(**cached["usage"]),
                f"{cached['provider']}(cached)",
            )

        for provider in self.get_llm_chain():
            try:
                text, usage = provider.generate_text(system_prompt, user_prompt)
                if provider.name != "deterministic_fallback":
                    self.cache.set(
                        "llm_text",
                        cache_payload,
                        {"text": text, "usage": usage.model_dump(), "provider": provider.name},
                    )
                return text, usage, provider.name
            except Exception as exc:  # noqa: BLE001
                if provider.name == "ollama":
                    self._ollama_unreachable = True
                logger.warning("Provider %s failed (%s); trying next fallback.", provider.name, exc)
                continue

        raise ProviderUnavailableError("All LLM providers failed.")
