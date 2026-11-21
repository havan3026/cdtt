"""Zero-dependency Free-Tier Cloud LLM reasoners (Google Gemini & Groq) using Python stdlib only.

Ideal for 24/7 free cloud hosting (Render.com Free 512 MB RAM, Hugging Face Spaces CPU) where
running a local Ollama model is impossible due to RAM limits. Local runs continue to use Ollama.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from quycheneu.llm.base import ANSWER_SYSTEM, PLAN_SYSTEM, format_sources
from quycheneu.llm.extractive import ExtractiveReasoner
from quycheneu.llm.ollama import LLMUnavailableError
from quycheneu.types import Chunk

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODELS = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b")
_THINK_TAG = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)


def _resolve_cloud_model(configured: str, default: str) -> str:
    """Use the provider's free default model if `configured` is empty or still points to an Ollama/retired model."""
    m = (configured or "").strip().lower()
    if not m or ":" in m or m.startswith(("qwen2.5", "gemini-2.5", "gemini-1.5", "gemini-2.0")):
        return default
    return m


class GeminiReasoner:
    """Google Gemini Free Tier via REST API (https://aistudio.google.com/apikey)."""

    name = "gemini"

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL, timeout: float = 45.0):
        self.api_key = api_key.strip()
        self.model = _resolve_cloud_model(model, DEFAULT_GEMINI_MODEL)
        self.timeout = timeout
        self.calls = 0
        self.tokens = 0

    def _chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "Chưa cấu hình khóa API cho Google Gemini (QUYCHENEU_API_KEY hoặc GEMINI_API_KEY)."
            )
        gen_cfg: dict = {"temperature": 0.0, "maxOutputTokens": 1024 if json_mode else 4096}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        candidates_to_try = [self.model] + [m for m in GEMINI_FALLBACK_MODELS if m != self.model]
        last_exc: Exception | None = None
        for attempt_idx, target_model in enumerate(candidates_to_try):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.api_key,
                    "User-Agent": "quycheneu/1.0",
                },
            )
            self.calls += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usageMetadata") or {}
                self.tokens += int(usage.get("totalTokenCount", 0))
                candidates = data.get("candidates") or []
                if not candidates:
                    return "I don't know based on your documents."
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                return text or "I don't know based on your documents."
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    err_obj = json.loads(exc.read().decode("utf-8", errors="replace"))
                    detail = (err_obj.get("error") or {}).get("message", "")
                except Exception:
                    pass
                last_exc = LLMUnavailableError(
                    f"Google Gemini API báo lỗi HTTP {exc.code} ({target_model}): {detail or exc.reason}"
                )
                if exc.code in (404, 429, 500, 502, 503, 504) and attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.8 * (attempt_idx + 1))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_exc = LLMUnavailableError(f"Không kết nối được Google Gemini API ({target_model}): {exc}")
                if attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.8)
                    continue
                raise last_exc from exc
        assert last_exc is not None
        raise last_exc

    def plan_queries(self, question: str) -> list[str]:
        try:
            raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
            queries = [q for q in json.loads(raw).get("queries", []) if isinstance(q, str) and q.strip()]
        except (LLMUnavailableError, json.JSONDecodeError, AttributeError):
            queries = []
        return queries[:3] or [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "") -> str:
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        ctx = (
            "Recent conversation context (for reference only; answer ONLY the current Question below, "
            "do NOT repeat answers to previous questions, and cite ONLY the numbered sources below):\n"
            f"{history}\n\n"
            if history else ""
        )
        user = f"{ctx}Sources:\n{format_sources(chunks)}\n\nQuestion: {question}"
        try:
            return self._chat(ANSWER_SYSTEM, user)
        except LLMUnavailableError as exc:
            msg = str(exc)
            if any(code in msg for code in ("HTTP 404", "HTTP 503", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 504")):
                return ExtractiveReasoner().answer(question, chunks, history=history)
            raise


class GroqReasoner:
    """Groq Cloud Free Tier via OpenAI-compatible REST API (https://console.groq.com/keys)."""

    name = "groq"

    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL, timeout: float = 45.0):
        self.api_key = api_key.strip()
        self.model = _resolve_cloud_model(model, DEFAULT_GROQ_MODEL)
        self.timeout = timeout
        self.calls = 0
        self.tokens = 0

    def _chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "Chưa cấu hình khóa API cho Groq Cloud (QUYCHENEU_API_KEY hoặc GROQ_API_KEY)."
            )
        candidates_to_try = [self.model] + [m for m in GROQ_FALLBACK_MODELS if m != self.model]
        last_exc: Exception | None = None
        for attempt_idx, target_model in enumerate(candidates_to_try):
            payload: dict = {
                "model": target_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": 512 if json_mode else 1500,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "quycheneu/1.0",
                },
            )
            self.calls += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                self.tokens += int(usage.get("total_tokens", 0))
                content = str(data["choices"][0]["message"]["content"] or "").strip()
                content = _THINK_TAG.sub("", content).strip()
                return content or "I don't know based on your documents."
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    err_obj = json.loads(exc.read().decode("utf-8", errors="replace"))
                    detail = (err_obj.get("error") or {}).get("message", "")
                except Exception:
                    pass
                last_exc = LLMUnavailableError(
                    f"Groq Cloud API báo lỗi HTTP {exc.code} ({target_model}): {detail or exc.reason}"
                )
                # On unavailable model (404) or temporary rate-limit/overload (429/5xx), try next free Groq model
                if exc.code in (404, 429, 500, 502, 503, 504) and attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.5 * (attempt_idx + 1))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_exc = LLMUnavailableError(f"Không kết nối được Groq Cloud API ({target_model}): {exc}")
                if attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.5)
                    continue
                raise last_exc from exc
        assert last_exc is not None
        raise last_exc

    def plan_queries(self, question: str) -> list[str]:
        try:
            raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
            queries = [q for q in json.loads(raw).get("queries", []) if isinstance(q, str) and q.strip()]
        except (LLMUnavailableError, json.JSONDecodeError, AttributeError):
            queries = []
        return queries[:3] or [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "") -> str:
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        ctx = (
            "Recent conversation context (for reference only; answer ONLY the current Question below, "
            "do NOT repeat answers to previous questions, and cite ONLY the numbered sources below):\n"
            f"{history}\n\n"
            if history else ""
        )
        user = f"{ctx}Sources:\n{format_sources(chunks)}\n\nQuestion: {question}"
        try:
            return self._chat(ANSWER_SYSTEM, user)
        except LLMUnavailableError as exc:
            msg = str(exc)
            if any(code in msg for code in ("HTTP 404", "HTTP 503", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 504")):
                return ExtractiveReasoner().answer(question, chunks, history=history)
            raise
