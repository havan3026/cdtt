"""Local LLM through Ollama's HTTP API (stdlib only, no extra dependency)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable

from quycheneu.llm.base import (
    OLLAMA_ANSWER_SYSTEM,
    PLAN_SYSTEM,
    build_answer_user_prompt,
    contains_cjk,
    parse_plan_queries,
    sanitize_non_cjk_response,
    strip_cjk_delta,
)
from quycheneu.types import Chunk

_SURVEY_TAIL_RE = re.compile(
    r"(?is)(?:\n|^)\s*(?:\d+\.\s*)?(?:thí\s+sinh|sinh\s+viên)\s+đánh\s+giá\s+về\s+sự\s+hài\s+lòng[\s\S]*$"
)
_SURVEY_URL_RE = re.compile(r"https?://\S*khao-sat-sinh-vien\S*", re.IGNORECASE)
_META_HEADER_RE = re.compile(r"^\[Văn bản:[^\]]+\]$")
_ARTICLE_HEAD_RE = re.compile(
    r"^(?:Điều\s+\d+\.|Chương\s+[IVX\d]+|Tên/nội dung học vụ:|Phụ lục\s+\w+|I{1,3}\.\s+)",
    re.IGNORECASE,
)


_LIST_ITEM_RE = re.compile(r"^(?:[a-zđ]\)|[-*•+]|\(\d+\)|\d+\.)\s+", re.IGNORECASE)


def compress_chunk_for_local(text: str, question: str, max_chars: int) -> str:
    """Clean boilerplate (survey links, extra blank lines) and extract a query-focused window
    within `max_chars` so small CPU LLMs prefill ~2x faster without losing the answer clause.
    """
    from quycheneu.storage.db import content_tokens_ascii, strip_accents

    cleaned = _SURVEY_TAIL_RE.sub("", text or "")
    cleaned = _SURVEY_URL_RE.sub("", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return ""
    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    # Keep concise document/article header lines so the LLM always retains version & article context.
    header_lines: list[str] = []
    body_start = 0
    header_chars = 0
    for idx, ln in enumerate(lines[:3]):
        if _META_HEADER_RE.match(ln) or (idx <= 1 and _ARTICLE_HEAD_RE.match(ln) and len(ln) <= 130):
            if header_chars + len(ln) + 1 <= min(190, max_chars // 2):
                header_lines.append(ln)
                header_chars += len(ln) + 1
                body_start = idx + 1
                continue
        break

    body_lines = lines[body_start:]
    if not body_lines:
        return joined[:max_chars].rstrip() + "…"

    q_asc = strip_accents(question).lower()
    q_toks = {t for t in content_tokens_ascii(question) if not re.fullmatch(r"k?\d{2}", t) and t != "khoa"}
    if not q_toks:
        q_toks = set(content_tokens_ascii(question))
    # Light domain-anchor boosts so query-focused windowing centers on the right clause even for colloquial phrasing
    if any(k in q_asc for k in ("giua ky", "giua ki", "qua trinh", "chuyen can", "di thi", "du thi", "cam thi")):
        q_toks |= {"chuyen", "can", "qua", "trinh", "40", "10", "5", "du", "thi", "de", "cuong"}
    if any(k in q_asc for k in ("co bau", "mang thai", "thai san", "de con", "sinh con", "xe tong", "tai nan", "nam vien", "nhap vien", "suc khoe", "bi benh", "nghi hoc")):
        q_toks |= {"thai", "san", "tai", "nan", "om", "nghi", "tam", "thoi", "bao", "luu", "dieu", "tri", "phong", "211", "cua"}
    if any(k in q_asc for k in ("ai phu trach", "phu trach", "chuyen vien", "lien he", "thay co nao")):
        q_toks |= {"chuyen", "vien", "phu", "trach", "email", "neu", "phong", "tiep", "nhan", "thoi", "diem"}
    if any(k in q_asc for k in ("ha bang", "giam di mot muc", "giam mot muc", "tut bang")):
        q_toks |= {"giam", "muc", "5", "hoc", "lai", "ky", "luat", "canh", "cao"}
    if any(k in q_asc for k in ("bang diem", "xac nhan bang diem")):
        q_toks |= {"bang", "diem", "qt_qldt", "mot", "cua", "210", "onegate"}
    if any(k in q_asc for k in ("chuyen diem", "chuyen nganh", "tuong duong", "het han")):
        q_toks |= {"tuong", "duong", "75", "4,5", "diem", "hieu", "luc", "chuyen", "doi", "tin", "chi", "le", "phi", "minh", "giang", "211"}
    if any(k in q_asc for k in ("tin chi toi thieu", "khoi luong toi thieu", "dang ky toi thieu")):
        q_toks |= {"toi", "thieu", "15", "12", "25", "khoi", "luong", "chua", "tich", "luy", "canh", "bao"}
    if any(k in q_asc for k in ("gia han", "qua han", "thoi gian toi da", "xoa ten")):
        q_toks |= {"toi", "da", "03", "nam", "6", "thoi", "hoc", "chuan", "dau", "ra", "chuong", "trinh", "thu", "hai", "giang"}
    if any(k in q_asc for k in ("tro lai hoc", "tiep tuc hoc", "sau bao luu")):
        q_toks |= {"tro", "lai", "tiep", "nhan", "mot", "tuan", "phong", "211", "giang", "giangln", "cua"}
    if any(k in q_asc for k in ("xep loai", "hang tot nghiep", "trung binh kha", "trung binh", "gioi", "xuat sac")):
        q_toks |= {"trung", "binh", "kha", "2,25", "2,49", "2,00", "2,24", "3,20", "3,60", "hang", "tot", "nghiep"}
    if any(k in q_asc for k in ("hoc bong", "khuyen khich")):
        q_toks |= {"15", "12", "4,5", "tin", "chi", "hoc", "bong", "ren", "luyen"}
    if any(k in q_asc for k in ("khong duoc chap nhan", "khong chap nhan", "toefl", "home edition", "hieu luc")):
        q_toks |= {"khong", "chap", "nhan", "toefl", "home", "edition", "2024", "hieu", "luc", "09/09/2022"}

    line_hit_sets: list[set[str]] = [q_toks & set(content_tokens_ascii(ln)) for ln in body_lines]

    budget = max(120, max_chars - header_chars - (4 if header_lines else 0))

    # Pick the contiguous line window that maximizes UNIQUE query tokens covered (so 4 repetitive
    # boilerplate lines cannot beat a concise exact clause/table row like "Trung bình khá" or "6 năm").
    best_range = (0, 0)
    best_score = -1.0
    n = len(body_lines)
    for start in range(n):
        used = 0
        win_unique: set[str] = set()
        total_hits = 0
        end = start
        while end < n:
            add_len = len(body_lines[end]) + (1 if end > start else 0)
            if used + add_len > budget:
                break
            used += add_len
            win_unique |= line_hit_sets[end]
            total_hits += len(line_hit_sets[end])
            end += 1
        if end == start:
            # Single line exceeds budget: still consider its score as a trimmed single-line candidate
            win_unique = set(line_hit_sets[start])
            total_hits = len(win_unique)
            end = start + 1
        win_score = len(win_unique) + 0.12 * total_hits + (0.20 / (start + 1))
        if win_score > best_score:
            best_score = win_score
            best_range = (start, end)

    w_start, w_end = best_range
    # If the selected window starts inside a list clause (e.g. "c) Bị ốm, thai sản hoặc tai nạn..."),
    # preserve its nearest preceding colon lead-in sentence ("Sinh viên được xin nghỉ học tạm thời ... sau:")
    # so legal clauses never lose their governing subject/verb!
    lead_in_line = ""
    if w_start > 0 and _LIST_ITEM_RE.match(body_lines[w_start]):
        for j in range(w_start - 1, -1, -1):
            if body_lines[j].endswith(":"):
                lead_in_line = body_lines[j]
                break

    eff_budget = budget - (len(lead_in_line) + 1 if lead_in_line else 0)
    if lead_in_line and eff_budget >= 140:
        selected_body: list[str] = []
        used = 0
        for ln in body_lines[w_start:w_end]:
            add_len = len(ln) + (1 if selected_body else 0)
            if selected_body and used + add_len > eff_budget:
                w_end = w_start + len(selected_body)
                break
            selected_body.append(ln)
            used += add_len
        body_text = "\n".join(selected_body)
        if len(body_text) > eff_budget:
            cut = max(body_text.rfind(". ", 0, eff_budget), body_text.rfind("; ", 0, eff_budget), body_text.rfind(" ", 0, eff_budget))
            body_text = body_text[: cut + 1 if cut > 40 else eff_budget].rstrip() + "…"
        elif w_end < n:
            body_text = body_text.rstrip() + "…"
        body_text = f"{lead_in_line}\n…\n{body_text}" if w_start > 1 else f"{lead_in_line}\n{body_text}"
        if header_lines:
            return "\n".join(header_lines) + "\n" + body_text
        return body_text

    selected_body = body_lines[w_start:w_end]
    body_text = "\n".join(selected_body)
    if len(body_text) > budget:
        cut = max(body_text.rfind(". ", 0, budget), body_text.rfind("; ", 0, budget), body_text.rfind(" ", 0, budget))
        body_text = body_text[: cut + 1 if cut > 40 else budget].rstrip() + "…"
    elif w_end < n:
        body_text = body_text.rstrip() + "…"

    if header_lines:
        sep = "\n…\n" if w_start > 0 else "\n"
        return "\n".join(header_lines) + sep + body_text
    return ("…\n" if w_start > 0 else "") + body_text


class LLMUnavailableError(RuntimeError):
    pass


class OllamaReasoner:
    name = "ollama"

    def __init__(self, model: str, url: str = "http://localhost:11434", timeout: float = 300.0):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout
        self.calls = 0
        self.tokens = 0  # prompt + completion tokens, for cost/latency research (RQ2)

    def _chat(self, system: str, user: str, *, json_mode: bool = False,
              on_token: Callable[[str], None] | None = None,
              allow_cjk: bool = False) -> str:
        stream_mode = on_token is not None and not json_mode
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": stream_mode,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "repeat_penalty": 1.15,
                "num_ctx": 3072,
                "num_predict": 100 if json_mode else 260,
            },
        }
        if json_mode:
            payload["format"] = "json"
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        self.calls += 1
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if stream_mode:
                    parts: list[str] = []
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        delta = str((chunk.get("message") or {}).get("content") or "")
                        if delta:
                            clean_delta = strip_cjk_delta(delta, allow_cjk=allow_cjk)
                            if clean_delta:
                                parts.append(clean_delta)
                                try:
                                    on_token(clean_delta)
                                except Exception:
                                    pass
                        if chunk.get("done"):
                            self.tokens += int(chunk.get("prompt_eval_count", 0)) + int(chunk.get("eval_count", 0))
                    return "".join(parts).strip()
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
        return parse_plan_queries(raw, question, max_queries=3)

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "",
               on_token: Callable[[str], None] | None = None) -> str:
        if not chunks:
            from quycheneu.guardrails import IDK

            return IDK
        # Keep local CPU prompts lean (fitting comfortably inside num_ctx=3072) while preserving full
        # primary articles/tables and rescuing lower-ranked chunks that cover missing query terms.
        from quycheneu.storage.db import content_tokens_ascii

        q_low = question.lower()
        is_compare = any(k in q_low for k in ("so sánh", "khác nhau", "phân biệt", "vs", "so sanh", "khac nhau"))
        if is_compare and len(chunks) >= 3:
            selected = list(chunks[:4])
            limits = (780, 780, 620, 620)[: len(selected)]
        else:
            # Keep injected short fact/contact chunks (id <= -100) in-place so [1], [2]... stay 1-to-1 aligned
            # with `draft.chunks`. Start lean with 2 doc chunks for fast CPU prefill, and ONLY extend to
            # chunk #3/#4 when a lower-ranked chunk covers >= 2 query tokens missing from top 2 (e.g. QD-604, QD_712 p.29).
            lead_facts = 0
            while lead_facts < len(chunks) and chunks[lead_facts].id <= -100 and lead_facts < 2:
                lead_facts += 1
            q_toks = {t for t in content_tokens_ascii(question) if not re.fullmatch(r"k?\d{2}", t) and t != "khoa"}
            if not q_toks:
                q_toks = set(content_tokens_ascii(question))
            selected = list(chunks[: lead_facts + 2])
            doc_part = selected[lead_facts:]
            if len(doc_part) == 2 and doc_part[0].score > 0 and doc_part[1].score < doc_part[0].score - 12.0:
                c1_toks = set(content_tokens_ascii(doc_part[0].text))
                c2_novel = len((q_toks - c1_toks) & set(content_tokens_ascii(doc_part[1].text)))
                if c2_novel < 2:
                    selected = selected[: lead_facts + 1]
            # Rescue chunk #3 or #4 (keeping contiguous prefix [1..N]) only if it supplies >= 2 missing query terms
            if len(selected) == lead_facts + 2 and len(chunks) > lead_facts + 2:
                top2_toks: set[str] = set()
                for c in selected:
                    top2_toks |= set(content_tokens_ascii(c.text))
                missing_toks = q_toks - top2_toks
                if len(missing_toks) >= 2:
                    rescue_end = len(selected)
                    for j in range(lead_facts + 2, min(len(chunks), lead_facts + 4)):
                        if len(missing_toks & set(content_tokens_ascii(chunks[j].text))) >= 2:
                            rescue_end = j + 1
                            missing_toks -= set(content_tokens_ascii(chunks[j].text))
                    if rescue_end > len(selected):
                        selected = list(chunks[:rescue_end])
            doc_limits = (1120, 680, 640, 620)
            doc_selected = selected[lead_facts:]
            raw_doc_limits = list(doc_limits[: len(doc_selected)])
            # Carry over unused char budget from short chunks (e.g. 580-char procedure cards)
            # to longer regulation articles in the same prompt (capped at 1150/chunk, zero total budget increase).
            spare = sum(max(0, lim - len(c.text)) for c, lim in zip(doc_selected, raw_doc_limits))
            for idx, c in enumerate(doc_selected):
                if spare <= 0:
                    break
                need = max(0, min(1150, len(c.text)) - raw_doc_limits[idx])
                give = min(spare, need)
                raw_doc_limits[idx] += give
                spare -= give
            limits = tuple(320 for _ in range(lead_facts)) + tuple(raw_doc_limits)
        compact = [
            Chunk(
                id=c.id, doc_id=c.doc_id, doc_title=c.doc_title, page=c.page,
                text=(
                    c.text[:lim] + ("…" if len(c.text) > lim else "")
                    if c.id <= -100
                    else compress_chunk_for_local(c.text, question, lim)
                ),
                course=c.course, kind=c.kind, score=c.score, label=c.label,
            )
            for c, lim in zip(selected, limits)
        ]
        user = build_answer_user_prompt(question, compact, history=history)
        raw = self._chat(OLLAMA_ANSWER_SYSTEM, user, on_token=on_token, allow_cjk=contains_cjk(question))
        return sanitize_non_cjk_response(raw, question)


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
