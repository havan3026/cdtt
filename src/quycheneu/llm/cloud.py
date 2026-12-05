"""Zero-dependency Free-Tier Cloud LLM reasoners (Google Gemini & Groq) using Python stdlib only.

Ideal for 24/7 free cloud hosting (Render.com Free 512 MB RAM, Hugging Face Spaces CPU) where
running a local Ollama model is impossible due to RAM limits. Local runs continue to use Ollama.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from quycheneu.config import resolve_api_key
from quycheneu.llm.base import (
    ANSWER_SYSTEM,
    PLAN_SYSTEM,
    build_answer_user_prompt,
    contains_cjk,
    get_http_client,
    parse_plan_queries,
    record_llm_usage,
    sanitize_non_cjk_response,
    set_last_fallback,
    strip_cjk_delta,
)
from quycheneu.llm.extractive import ExtractiveReasoner
from quycheneu.llm.ollama import LLMUnavailableError
from quycheneu.types import Chunk

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODELS = ("openai/gpt-oss-120b", "llama-3.3-70b-versatile", "qwen/qwen3-32b")
_THINK_TAG = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_RETRY_IN_RE = re.compile(r"try\s+again\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)?", re.IGNORECASE)


def _parse_retry_wait(retry_after_header: str | None, detail: str, *, default_s: float = 1.0, max_s: float = 5.0) -> float:
    """Extract wait duration (seconds) from HTTP Retry-After header or Groq error body."""
    if retry_after_header:
        try:
            return min(max_s, max(0.3, float(retry_after_header)))
        except ValueError:
            pass
    m = _RETRY_IN_RE.search(detail or "")
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            val /= 1000.0
        elif unit == "m":
            val *= 60.0
        return min(max_s, max(0.5, val + 0.5))
    return min(max_s, max(0.3, default_s))


class _HTTPResponseError(Exception):
    def __init__(self, status_code: int, reason: str, body: str, headers: dict | None = None):
        super().__init__(f"HTTP {status_code}: {reason}")
        self.code = status_code
        self.reason = reason
        self.body = body
        self.headers = headers or {}


def _http_post_json(
    url: str,
    payload: dict,
    headers: dict[str, str],
    *,
    timeout: float,
    stream: bool,
    on_line: Callable[[str], None] | None = None,
) -> dict | None:
    """POST JSON using pooled keep-alive `httpx.Client` when available, falling back to `urllib.request`."""
    client = get_http_client()
    if client is not None:
        import httpx

        try:
            if stream:
                with client.stream("POST", url, json=payload, headers=headers, timeout=timeout) as resp:
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", errors="replace")
                        raise _HTTPResponseError(resp.status_code, resp.reason_phrase or "", body, dict(resp.headers))
                    for line in resp.iter_lines():
                        if on_line is not None:
                            on_line(line)
                return None
            resp = client.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code >= 400:
                raise _HTTPResponseError(resp.status_code, resp.reason_phrase or "", resp.text, dict(resp.headers))
            return resp.json()
        except _HTTPResponseError:
            raise
        except httpx.TimeoutException as exc:
            raise TimeoutError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise urllib.error.URLError(str(exc)) from exc

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if stream:
                for raw_line in resp:
                    if on_line is not None:
                        on_line(raw_line.decode("utf-8", errors="replace"))
                return None
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        hdrs = dict(exc.headers.items()) if exc.headers else {}
        raise _HTTPResponseError(exc.code, str(exc.reason or ""), body, hdrs) from exc

PROVIDER_MODELS: dict[str, list[dict[str, str]]] = {
    "groq": [
        {"id": "openai/gpt-oss-120b", "label": "openai/gpt-oss-120b (Mặc định · Suy luận mạnh)"},
        {"id": "llama-3.3-70b-versatile", "label": "llama-3.3-70b-versatile (Llama 3.3 70B · Nhanh & tiếng Việt tốt)"},
        {"id": "qwen/qwen3-32b", "label": "qwen/qwen3-32b (Qwen3 32B · Mạnh tiếng Việt)"},
    ],
    "gemini": [
        {"id": "gemini-3.8-flash", "label": "gemini-3.8-flash (Mặc định · Cân bằng tốc độ & chất lượng)"},
        {"id": "gemini-3.5-flash-lite", "label": "gemini-3.5-flash-lite (Nhẹ · Tiết kiệm quota Free Tier)"},
    ],
    "ollama": [
        {"id": "qwen2.5:3b", "label": "qwen2.5:3b (Mặc định · Nhẹ, chạy mượt RAM 8GB)"},
        {"id": "qwen2.5:7b", "label": "qwen2.5:7b (Chất lượng cao · Cần RAM ≥ 12GB)"},
        {"id": "llama3.2:3b", "label": "llama3.2:3b (Llama 3.2 3B cục bộ)"},
    ],
    "extractive": [
        {"id": "extractive", "label": "extractive (Trích xuất nguyên văn Offline · 0 LLM)"},
    ],
}


def _resolve_cloud_model(configured: str, default: str, *, provider: str = "") -> str:
    """Use the provider's free default model if `configured` is empty, retired, or belongs to a different provider."""
    m = (configured or "").strip().lower()
    if not m or ":" in m or m == "extractive":
        return default
    if provider == "gemini":
        if not m.startswith("gemini-") or m.startswith(("gemini-1.0", "gemini-1.5", "gemini-2.0", "gemini-2.5")):
            return default
        return m
    if provider == "groq":
        if m.startswith(("gemini-", "qwen2.5")):
            return default
        return m
    if m.startswith(("qwen2.5", "gemini-1.0", "gemini-1.5", "gemini-2.0", "gemini-2.5")):
        return default
    return m


def _trim_cloud_chunks(chunks: list[Chunk], *, max_chunks: int = 5, max_chars: int = 1450) -> list[Chunk]:
    """Keep cloud prompts comfortably under Groq/Gemini Free Tier TPM limits without truncating ~900-char chunks."""
    out: list[Chunk] = []
    for c in chunks[:max_chunks]:
        if c.id <= -100 or len(c.text) <= max_chars:
            out.append(c)
        else:
            out.append(
                Chunk(
                    id=c.id, doc_id=c.doc_id, doc_title=c.doc_title, page=c.page,
                    text=c.text[:max_chars] + "…", course=c.course, kind=c.kind,
                    score=c.score, label=c.label,
                )
            )
    return out


class GeminiReasoner:
    """Google Gemini Free Tier via REST API (https://aistudio.google.com/apikey)."""

    name = "gemini"

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL, timeout: float = 45.0):
        self.api_key = api_key.strip()
        self.model = _resolve_cloud_model(model, DEFAULT_GEMINI_MODEL, provider="gemini")
        self.timeout = timeout
        self._lock = threading.Lock()
        self.calls = 0
        self.tokens = 0
        self.last_fallback = ""

    def _add_stats(self, *, calls: int = 0, tokens: int = 0) -> None:
        with self._lock:
            self.calls += calls
            self.tokens += tokens
        record_llm_usage(calls=calls, tokens=tokens)

    def _chat(self, system: str, user: str, *, json_mode: bool = False,
              on_token: Callable[[str], None] | None = None) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "Chưa cấu hình khóa API cho Google Gemini (QUYCHENEU_API_KEY hoặc GEMINI_API_KEY)."
            )
        stream_mode = on_token is not None and not json_mode
        gen_cfg: dict = {"temperature": 0.0, "maxOutputTokens": 1024 if json_mode else 4096}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
            "User-Agent": "quycheneu/1.0",
        }
        candidates_to_try = [self.model] + [m for m in GEMINI_FALLBACK_MODELS if m != self.model]
        last_exc: Exception | None = None
        for attempt_idx, target_model in enumerate(candidates_to_try):
            action = "streamGenerateContent?alt=sse" if stream_mode else "generateContent"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:{action}"
            self._add_stats(calls=1)
            try:
                if stream_mode:
                    parts_out: list[str] = []
                    last_tokens = [0]

                    def _on_sse(raw_line: str) -> None:
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            return
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            return
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            return
                        usage = chunk.get("usageMetadata") or {}
                        if usage.get("totalTokenCount"):
                            last_tokens[0] = int(usage["totalTokenCount"])
                        cands = chunk.get("candidates") or []
                        if not cands:
                            return
                        for p in (cands[0].get("content") or {}).get("parts") or []:
                            delta = str(p.get("text", ""))
                            if delta:
                                parts_out.append(delta)
                                try:
                                    on_token(delta)
                                except Exception:
                                    pass

                    _http_post_json(url, payload, headers, timeout=self.timeout, stream=True, on_line=_on_sse)
                    self._add_stats(tokens=last_tokens[0])
                    text = "".join(parts_out).strip()
                    return text or "I don't know based on your documents."

                data = _http_post_json(url, payload, headers, timeout=self.timeout, stream=False) or {}
                usage = data.get("usageMetadata") or {}
                self._add_stats(tokens=int(usage.get("totalTokenCount", 0)))
                candidates = data.get("candidates") or []
                if not candidates:
                    return "I don't know based on your documents."
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                return text or "I don't know based on your documents."
            except _HTTPResponseError as exc:
                detail = ""
                try:
                    err_obj = json.loads(exc.body)
                    detail = (err_obj.get("error") or {}).get("message", "")
                except Exception:
                    pass
                last_exc = LLMUnavailableError(
                    f"Google Gemini API báo lỗi HTTP {exc.code} ({target_model}): {detail or exc.reason}"
                )
                if exc.code in (404, 429, 500, 502, 503, 504) and attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.5 * (attempt_idx + 1))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_exc = LLMUnavailableError(f"Không kết nối được Google Gemini API ({target_model}): {exc}")
                if attempt_idx + 1 < len(candidates_to_try):
                    time.sleep(0.5)
                    continue
                raise last_exc from exc
        assert last_exc is not None
        raise last_exc

    def plan_queries(self, question: str) -> list[str]:
        try:
            raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
            return parse_plan_queries(raw, question, max_queries=3)
        except LLMUnavailableError:
            return [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "",
               on_token: Callable[[str], None] | None = None) -> str:
        self.last_fallback = ""
        set_last_fallback("")
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        trimmed = _trim_cloud_chunks(chunks, max_chunks=5, max_chars=1450)
        user = build_answer_user_prompt(question, trimmed, history=history)
        try:
            return sanitize_non_cjk_response(self._chat(ANSWER_SYSTEM, user, on_token=on_token), question)
        except LLMUnavailableError as exc:
            msg = str(exc)
            # Optional cross-provider fallback to Groq if a Groq API key is configured
            groq_key = resolve_api_key("groq")
            if groq_key and groq_key != self.api_key and any(
                code in msg for code in ("HTTP 404", "HTTP 413", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
            ):
                try:
                    fb = GroqReasoner(groq_key)
                    ans = sanitize_non_cjk_response(fb._chat(ANSWER_SYSTEM, user, on_token=on_token), question)
                    with self._lock:
                        self.calls += fb.calls
                        self.tokens += fb.tokens
                    return ans
                except LLMUnavailableError:
                    pass
            if any(code in msg for code in ("HTTP 404", "HTTP 413", "HTTP 503", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 504")):
                self.last_fallback = msg[:160]
                set_last_fallback(msg[:160])
                return ExtractiveReasoner().answer(question, chunks, history=history)
            raise


class GroqReasoner:
    """Groq Cloud Free Tier via OpenAI-compatible REST API (https://console.groq.com/keys)."""

    name = "groq"

    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL, timeout: float = 45.0):
        self.api_key = api_key.strip()
        self.model = _resolve_cloud_model(model, DEFAULT_GROQ_MODEL, provider="groq")
        self.timeout = timeout
        self._lock = threading.Lock()
        self.calls = 0
        self.tokens = 0
        self.last_fallback = ""
        self._unavailable_models: set[str] = set()

    def _add_stats(self, *, calls: int = 0, tokens: int = 0) -> None:
        with self._lock:
            self.calls += calls
            self.tokens += tokens
        record_llm_usage(calls=calls, tokens=tokens)

    def _chat(self, system: str, user: str, *, json_mode: bool = False,
              models_override: list[str] | None = None,
              on_token: Callable[[str], None] | None = None,
              rate_limit_retries: int = 0) -> str:
        if not self.api_key:
            raise LLMUnavailableError(
                "Chưa cấu hình khóa API cho Groq Cloud (QUYCHENEU_API_KEY hoặc GROQ_API_KEY)."
            )
        stream_mode = on_token is not None and not json_mode
        base_candidates = (
            list(models_override)
            if models_override is not None
            else [self.model] + [m for m in GROQ_FALLBACK_MODELS if m != self.model]
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "quycheneu/1.0",
        }
        last_exc: Exception | None = None
        for round_idx in range(max(0, rate_limit_retries) + 1):
            with self._lock:
                unavailable = set(self._unavailable_models)
            candidates_to_try = [m for m in base_candidates if m not in unavailable] or base_candidates
            saw_rate_limit = False
            suggested_wait = 1.5 * (round_idx + 1)
            for attempt_idx, target_model in enumerate(candidates_to_try):
                # Reasoning models need extra budget for internal thinking; fast Llama models stay lean to protect Groq TPM.
                is_reasoning = any(k in target_model for k in ("gpt-oss", "qwen3", "deepseek-r1"))
                max_toks = (900 if is_reasoning else 300) if json_mode else (1400 if is_reasoning else 700)
                payload: dict = {
                    "model": target_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_toks,
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
                if stream_mode:
                    payload["stream"] = True
                self._add_stats(calls=1)
                try:
                    if stream_mode:
                        parts_out: list[str] = []
                        in_think = [False]

                        def _on_groq_sse(raw_line: str) -> None:
                            line = raw_line.strip()
                            if not line.startswith("data:"):
                                return
                            data_str = line[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                return
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                return
                            u = (chunk.get("x_groq") or {}).get("usage") or chunk.get("usage") or {}
                            if u.get("total_tokens"):
                                self._add_stats(tokens=int(u["total_tokens"]))
                            choices = chunk.get("choices") or []
                            if not choices:
                                return
                            delta = str((choices[0].get("delta") or {}).get("content") or "")
                            if not delta:
                                return
                            parts_out.append(delta)
                            if "<think>" in delta:
                                in_think[0] = True
                            if in_think[0]:
                                if "</think>" in delta:
                                    in_think[0] = False
                                    after = delta.split("</think>", 1)[1]
                                    if after:
                                        try:
                                            on_token(after)
                                        except Exception:
                                            pass
                                return
                            try:
                                on_token(delta)
                            except Exception:
                                pass

                        _http_post_json(
                            "https://api.groq.com/openai/v1/chat/completions",
                            payload,
                            headers,
                            timeout=self.timeout,
                            stream=True,
                            on_line=_on_groq_sse,
                        )
                        content = _THINK_TAG.sub("", "".join(parts_out)).strip()
                        return content or "I don't know based on your documents."

                    data = _http_post_json(
                        "https://api.groq.com/openai/v1/chat/completions",
                        payload,
                        headers,
                        timeout=self.timeout,
                        stream=False,
                    ) or {}
                    usage = data.get("usage") or {}
                    self._add_stats(tokens=int(usage.get("total_tokens", 0)))
                    content = str(data["choices"][0]["message"]["content"] or "").strip()
                    content = _THINK_TAG.sub("", content).strip()
                    return content or "I don't know based on your documents."
                except _HTTPResponseError as exc:
                    detail = ""
                    try:
                        err_obj = json.loads(exc.body)
                        detail = (err_obj.get("error") or {}).get("message", "")
                    except Exception:
                        pass
                    if exc.code == 404:
                        with self._lock:
                            self._unavailable_models.add(target_model)
                    err = LLMUnavailableError(
                        f"Groq Cloud API báo lỗi HTTP {exc.code} ({target_model}): {detail or exc.reason}"
                    )
                    if exc.code == 429:
                        saw_rate_limit = True
                        retry_after = exc.headers.get("Retry-After") or exc.headers.get("retry-after")
                        suggested_wait = _parse_retry_wait(
                            retry_after, detail, default_s=1.5 * (round_idx + 1), max_s=5.0
                        )
                        last_exc = err
                    elif not saw_rate_limit or last_exc is None:
                        last_exc = err
                    # On unavailable model (404), payload/TPM too large (413), or rate-limit/overload (429/5xx), try next free Groq model
                    if exc.code in (404, 413, 429, 500, 502, 503, 504) and attempt_idx + 1 < len(candidates_to_try):
                        wait_s = min(1.0, suggested_wait) if exc.code == 429 else 0.3 * (attempt_idx + 1)
                        time.sleep(wait_s)
                        continue
                    if saw_rate_limit and round_idx < rate_limit_retries:
                        break
                    raise last_exc from exc
                except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                    last_exc = LLMUnavailableError(f"Không kết nối được Groq Cloud API ({target_model}): {exc}")
                    if attempt_idx + 1 < len(candidates_to_try):
                        time.sleep(0.4)
                        continue
                    raise last_exc from exc
            if saw_rate_limit and round_idx < rate_limit_retries:
                time.sleep(suggested_wait)
                continue
            break
        assert last_exc is not None
        raise last_exc

    def plan_queries(self, question: str) -> list[str]:
        try:
            raw = self._chat(PLAN_SYSTEM, question, json_mode=True)
            return parse_plan_queries(raw, question, max_queries=3)
        except LLMUnavailableError:
            return [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "",
               on_token: Callable[[str], None] | None = None) -> str:
        self.last_fallback = ""
        set_last_fallback("")
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        # Keep full regulation chunks (<= 1450 chars, covering ~900-char chunks + expanded clauses + version header)
        # while capping oversized personal chunks so multi-turn chats stay within Groq Free Tier TPM limits.
        trimmed = _trim_cloud_chunks(chunks, max_chunks=5, max_chars=1450)
        user = build_answer_user_prompt(question, trimmed, history=history)
        try:
            return sanitize_non_cjk_response(self._chat(ANSWER_SYSTEM, user, on_token=on_token), question)
        except LLMUnavailableError as exc:
            msg = str(exc)
            # If prompt still exceeded Groq Free Tier TPM (413/429), retry once with a compact 3-source prompt
            if ("HTTP 413" in msg or "HTTP 429" in msg) and len(user) > 2200:
                compact_chunks = _trim_cloud_chunks(chunks, max_chunks=3, max_chars=980)
                compact_user = build_answer_user_prompt(question, compact_chunks)
                try:
                    return sanitize_non_cjk_response(
                        self._chat(
                            ANSWER_SYSTEM, compact_user,
                            models_override=["llama-3.3-70b-versatile", "qwen/qwen3-32b"],
                            on_token=on_token,
                        ),
                        question,
                    )
                except LLMUnavailableError as exc2:
                    msg = str(exc2)
            # Optional cross-provider fallback to Google Gemini Free Tier if a Gemini API key is configured
            gemini_key = resolve_api_key("gemini")
            if gemini_key and gemini_key != self.api_key and any(
                code in msg for code in ("HTTP 404", "HTTP 413", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
            ):
                try:
                    fb = GeminiReasoner(gemini_key)
                    ans = sanitize_non_cjk_response(fb._chat(ANSWER_SYSTEM, user, on_token=on_token), question)
                    with self._lock:
                        self.calls += fb.calls
                        self.tokens += fb.tokens
                    return ans
                except LLMUnavailableError:
                    pass
            if any(code in msg for code in ("HTTP 404", "HTTP 413", "HTTP 503", "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 504")):
                self.last_fallback = msg[:160]
                set_last_fallback(msg[:160])
                return ExtractiveReasoner().answer(question, chunks, history=history)
            raise
