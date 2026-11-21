"""Local LLM through Ollama's HTTP API (stdlib only, no extra dependency)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from quycheneu.llm.base import ANSWER_SYSTEM, PLAN_SYSTEM, format_sources
from quycheneu.types import Chunk


class LLMUnavailableError(RuntimeError):
    pass


class OllamaReasoner:
    name = "ollama"

    def __init__(self, model: str, url: str = "http://localhost:11434", timeout: float = 300.0):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout
        self.calls = 0
        self.tokens = 0  # prompt + completion tokens, for cost/latency research (RQ2)

    def _chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "repeat_penalty": 1.15,
                "num_ctx": 3072,
                "num_predict": 120 if json_mode else 420,
            },
        }
        if json_mode:
            payload["format"] = "json"
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        self.calls += 1
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            self.tokens += int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0))
            return data["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = json.loads(exc.read().decode("utf-8", errors="replace")).get("error", "")
            except Exception:
                pass
            detail = f" (chi tiết từ Ollama: {body})" if body else f" (HTTP {exc.code})"
            raise LLMUnavailableError(
                f"Ollama báo lỗi khi chạy model '{self.model}'{detail}. "
                "Thường do thiếu RAM/VRAM cho model 7B; hãy chuyển sang model 3B: "
                "`$env:QUYCHENEU_LLM_MODEL='qwen2.5:3b'` hoặc chạy offline: `$env:QUYCHENEU_LLM='extractive'`."
            ) from exc
        except TimeoutError as exc:
            raise LLMUnavailableError(
                f"Ollama model '{self.model}' bị quá thời gian chờ (Timeout sau {self.timeout:.0f}s). "
                "Bạn có thể chuyển sang model nhẹ hơn: `$env:QUYCHENEU_LLM_MODEL='qwen2.5:3b'` hoặc chạy offline: `$env:QUYCHENEU_LLM='extractive'`."
            ) from exc
        except (urllib.error.URLError, KeyError) as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise LLMUnavailableError(
                    f"Ollama model '{self.model}' bị quá thời gian chờ (Timeout sau {self.timeout:.0f}s). "
                    "Bạn có thể chuyển sang model nhẹ hơn: `$env:QUYCHENEU_LLM_MODEL='qwen2.5:3b'` hoặc chạy offline: `$env:QUYCHENEU_LLM='extractive'`."
                ) from exc
            raise LLMUnavailableError(
                f"Could not reach Ollama model '{self.model}' at {self.url}. Is `ollama serve` running and "
                f"the model pulled (`ollama pull {self.model}`)? Or set QUYCHENEU_LLM=extractive."
            ) from exc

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
        # Keep local prompt compact (top 4 sources, <= 850 chars each) so small local models stay
        # safely inside `num_ctx=3072` (never evicting ANSWER_SYSTEM) and prefill 2x faster on CPU.
        compact = [
            Chunk(
                id=c.id, doc_id=c.doc_id, doc_title=c.doc_title, page=c.page,
                text=c.text[:850] + ("…" if len(c.text) > 850 else ""),
                course=c.course, kind=c.kind, score=c.score, label=c.label,
            )
            for c in chunks[:4]
        ]
        ctx = (
            "Recent conversation context (for reference only; answer ONLY the current Question below, "
            "do NOT repeat answers to previous questions, and cite ONLY the numbered sources below):\n"
            f"{history}\n\n"
            if history else ""
        )
        user = f"{ctx}Sources:\n{format_sources(compact)}\n\nQuestion: {question}"
        return self._chat(ANSWER_SYSTEM, user)


def ollama_status(model: str, url: str = "http://localhost:11434", timeout: float = 3.0) -> tuple[bool, str]:
    """Check whether Ollama is running and has `model`. Returns (ok, human-readable message)."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=timeout) as resp:
            names = [m["name"] for m in json.loads(resp.read()).get("models", [])]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, "Ollama is not running (install it from https://ollama.com, then run `ollama serve`)."
    if any(n == model or n.split(":")[0] == model or n == f"{model}:latest" for n in names):
        return True, f"Using local model '{model}'."
    available = ", ".join(names) or "none"
    return False, f"Model '{model}' is not downloaded (run `ollama pull {model}`). Downloaded models: {available}."


def warm_up(model: str, url: str = "http://localhost:11434", timeout: float = 600.0) -> float:
    """Load a model into memory with a tiny request. Returns the seconds it took (cold-start time)."""
    import time

    payload = {"model": model, "prompt": "Reply with OK.", "stream": False, "options": {"num_predict": 2}}
    req = urllib.request.Request(f"{url.rstrip('/')}/api/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()
    return time.perf_counter() - start


def unload(model: str, url: str = "http://localhost:11434") -> None:
    """Free the model's memory now (keep_alive=0) so the next model doesn't compete for RAM."""
    payload = {"model": model, "keep_alive": 0}
    req = urllib.request.Request(f"{url.rstrip('/')}/api/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()
    except (urllib.error.URLError, TimeoutError):
        pass
