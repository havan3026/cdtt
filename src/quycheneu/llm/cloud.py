"""Zero-dependency Free-Tier Cloud LLM reasoners (Google Gemini & Groq) using Python stdlib only.

Ideal for 24/7 free cloud hosting (Render.com Free 512 MB RAM, Hugging Face Spaces CPU) where
running a local Ollama model is impossible due to RAM limits. Local runs continue to use Ollama.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from quycheneu.llm.base import ANSWER_SYSTEM, PLAN_SYSTEM, format_sources
from quycheneu.llm.ollama import LLMUnavailableError
from quycheneu.types import Chunk

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def _resolve_cloud_model(configured: str, default: str) -> str:
    """Use the provider's free default model if `configured` is empty or still points to an Ollama/retired model."""
    m = (configured or "").strip()
    if not m or ":" in m or m.lower().startswith(("qwen2.5", "gemini-2.5", "gemini-1.5", "gemini-2.0")):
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
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gen_cfg: dict = {"temperature": 0.0, "maxOutputTokens": 256 if json_mode else 700}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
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
            raise LLMUnavailableError(
                f"Google Gemini API báo lỗi HTTP {exc.code} ({self.model}): {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            raise LLMUnavailableError(f"Không kết nối được Google Gemini API ({self.model}): {exc}") from exc

    def plan_queries(self, question: str) -> list[str]:
        raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
        try:
            queries = [q for q in json.loads(raw).get("queries", []) if isinstance(q, str) and q.strip()]
        except (json.JSONDecodeError, AttributeError):
            queries = []
        return queries[:3] or [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "") -> str:
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        ctx = (
            "Recent conversation context (for reference only; cite ONLY the numbered sources below):\n"
            f"{history}\n\n"
            if history else ""
        )
        user = f"{ctx}Sources:\n{format_sources(chunks)}\n\nQuestion: {question}"
        return self._chat(ANSWER_SYSTEM, user)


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
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 256 if json_mode else 700,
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
            return str(data["choices"][0]["message"]["content"]).strip()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                err_obj = json.loads(exc.read().decode("utf-8", errors="replace"))
                detail = (err_obj.get("error") or {}).get("message", "")
            except Exception:
                pass
            raise LLMUnavailableError(
                f"Groq Cloud API báo lỗi HTTP {exc.code} ({self.model}): {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            raise LLMUnavailableError(f"Không kết nối được Groq Cloud API ({self.model}): {exc}") from exc

    def plan_queries(self, question: str) -> list[str]:
        raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
        try:
            queries = [q for q in json.loads(raw).get("queries", []) if isinstance(q, str) and q.strip()]
        except (json.JSONDecodeError, AttributeError):
            queries = []
        return queries[:3] or [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "") -> str:
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        ctx = (
            "Recent conversation context (for reference only; cite ONLY the numbered sources below):\n"
            f"{history}\n\n"
            if history else ""
        )
        user = f"{ctx}Sources:\n{format_sources(chunks)}\n\nQuestion: {question}"
        return self._chat(ANSWER_SYSTEM, user)
