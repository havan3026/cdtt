"""FastAPI web portal for Học vụ NEU (`quycheneu web [--demo]`).

Provides two strictly separated areas:
- Public Student Portal: Multi-turn Q&A with session-isolated personal file uploads + complete User Guide.
- Protected Admin Portal: Architecture/MVP overview, Document Management (synced to `evals/data/demo_docs/`),
  Question History & Observability (Traces + Audit + CSV export), Live Evals (`evals/results/` & `qa.jsonl`),
  and Guardrails & Security (G1/G2/G3 live sandbox, `.env` runtime config, `official_contacts.json`).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import csv
import datetime as dt
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import statistics
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from quycheneu.app import App, build_app
from quycheneu.config import DEMO_DIR, DEMO_PASSPHRASE, REPO_ROOT, Settings, load_dotenv, resolve_api_key, save_env_updates
from quycheneu.demo import load_manifest, register_in_manifest, unregister_from_manifest
from quycheneu.graph import KnowledgeGraph
from quycheneu.guardrails import check_input, check_pii
from quycheneu.guardrails.pii import (
    PII_PATTERNS,
    default_contacts_path,
    find_pii,
    inspect_document_contacts,
    load_official_contacts,
    save_official_contacts,
)
from quycheneu.ingest import ingest_file
from quycheneu.ingest.parsers import SUPPORTED, UnsupportedFileError, parse
from quycheneu.llm import LLMUnavailableError, ollama_status
from quycheneu.llm.cloud import DEFAULT_GEMINI_MODEL, DEFAULT_GROQ_MODEL, PROVIDER_MODELS, _resolve_cloud_model
from quycheneu.vault import VaultLockedError
from quycheneu.versioning import (
    VALIDITY_LABELS,
    VersionMetadata,
    delete_version_override,
    extract_version_metadata,
    save_version_override,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PUBLIC_ASSETS_DIR = Path(__file__).resolve().parent.parent / "ui" / "public"
EVAL_DATA_DIR = REPO_ROOT / "evals" / "data"
DEMO_DOCS_DIR = EVAL_DATA_DIR / "demo_docs"
EVAL_RESULTS_DIR = REPO_ROOT / "evals" / "results"
USER_GUIDE_PATH = REPO_ROOT / "docs" / "USER_GUIDE.md"

ADMIN_COOKIE = "quycheneu_admin_token"

STARTER_QUESTIONS: list[dict[str, str]] = [
    {"category": "Tốt nghiệp (GPA)", "q": "Điểm trung bình tích lũy bao nhiêu thì được tốt nghiệp loại Giỏi?"},
    {"category": "Học bổng", "q": "Điều kiện để được xét học bổng khuyến khích học tập là gì?"},
    {"category": "Điểm rèn luyện", "q": "Bao nhiêu điểm rèn luyện thì được loại Tốt?"},
    {"category": "Cảnh báo học tập", "q": "Sinh viên năm thứ nhất bị cảnh báo học tập khi điểm trung bình tích lũy dưới bao nhiêu?"},
    {"category": "Thủ tục học vụ", "q": "Thủ tục xin nghỉ học tạm thời cần điều kiện và thời gian giải quyết như thế nào?"},
    {"category": "So sánh theo khóa", "q": "Sinh viên K60 và K66 xếp loại tốt nghiệp khác nhau như thế nào?"},
    {"category": "Tải văn bản gốc", "q": "Cho tôi tải file quy chế đào tạo đại học 2025"},
]


# ---- Pydantic payloads -------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="web-default", min_length=1, max_length=128)


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., min_length=4, max_length=128)
    rating: int = Field(..., ge=-1, le=1)
    comment: str = Field(default="", max_length=600)
    session_id: str = Field(default="web-default", max_length=128)


class PromoteGapRequest(BaseModel):
    trace_id: str = ""
    id: str = ""
    intent: str = "explain"
    question: str = Field(..., min_length=3, max_length=1000)
    expect_contains: list[str] = Field(default_factory=list)
    expect_source: str = ""
    reference_answer: str = ""
    expect_idk: bool = False


class SessionResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class AdminLoginRequest(BaseModel):
    password: str = Field(..., min_length=1)


class SettingsUpdateRequest(BaseModel):
    llm_backend: str | None = None
    llm_model: str | None = None
    ollama_url: str | None = None
    tau_fast: float | None = None
    top_k: int | None = None
    memory_turns: int | None = None
    grounding: str | None = None
    grounding_policy: str | None = None
    tau_grounding: float | None = None
    allow_work_emails: bool | None = None
    admin_password: str | None = None


class DocMetadataRequest(BaseModel):
    doc_number: str = ""
    issued_date: str = ""
    effective_date: str = ""
    audience: str = "Đại học chính quy"
    cohort_from: int | None = None
    cohort_to: int | None = None
    validity_status: str = "active"
    relation_type: str = ""
    related_doc: str = ""
    note: str = ""


class EvalRunRequest(BaseModel):
    backend: str = "extractive"
    use_judge: bool = False
    judge_backend: str = "auto"
    include_multiturn: bool = True


class QAItemRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=40)
    intent: str = "fact_lookup"
    question: str = Field(..., min_length=3)
    expect_contains: list[str | list[str]] = Field(default_factory=list)
    expect_source: str = ""
    reference_answer: str = ""
    expect_idk: bool = False


class GuardrailTestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3000)
    question: str = ""


class OfficialContactRequest(BaseModel):
    unit: str = Field(..., min_length=2)
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    website: str = ""
    address: str = ""
    source: str = ""
    updated_at: str = ""


class ApproveDocContactsRequest(BaseModel):
    merge_unit_index: int | None = None
    unit: str = ""
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    website: str = ""
    address: str = ""
    source: str = ""


class GuideUpdateRequest(BaseModel):
    content: str = Field(..., min_length=10)


# ---- Security & Concurrency Helpers ------------------------------------------------------------
class _RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_hits: int, window_s: float):
        self.max_hits = max(1, max_hits)
        self.window_s = max(1.0, window_s)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_hits:
                retry_after = max(1, int(self.window_s - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            if len(self._buckets) > 2048:
                stale = [k for k, v in self._buckets.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
            return True, 0


def _client_ip(request: Request) -> str:
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _is_https_request(request: Request) -> bool:
    if os.environ.get("QUYCHENEU_COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes"):
        return True
    proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


_STAGE_LABELS: dict[str, str] = {
    "s1.guard.input": "🛡️ Đang kiểm tra an toàn đầu vào (Guardrail G1)...",
    "s1.normalize": "✍️ Đang chuẩn hóa câu hỏi sinh viên...",
    "s1.memory": "🔗 Đang nối ngữ cảnh hội thoại phiên...",
    "s1.router": "⚡ Đang phân loại ý định (System 1 Router)...",
    "s1.score_calc": "🧮 Đang tính toán quy đổi điểm / điều kiện học vụ...",
    "s1.grade_table": "📊 Đang đối chiếu bảng quy đổi điểm chữ...",
    "s1.chitchat": "💬 Đang phản hồi nhanh...",
    "s1.contacts_lookup": "📞 Đang tra cứu danh mục liên hệ công vụ...",
    "s1.facts_lookup": "⚡ Đang tra cứu nhanh bảng Facts...",
    "s1.fetch_doc": "📂 Đang tìm tệp văn bản gốc...",
    "escalate": "🧠 Chuyển sang System 2 Agent tra cứu chuyên sâu...",
    "s2.plan": "📝 Đang viết lại truy vấn theo thuật ngữ quy chế NEU...",
    "s2.tool.library_search": "🔎 Đang tìm kiếm trong kho 76 văn bản quy chế...",
    "s2.tool.vault_search": "🔒 Đang tìm kiếm trong tài liệu cá nhân của phiên...",
    "s2.tool.search": "🔎 Đang tìm kiếm tổng hợp (Hybrid FTS5 + Vector)...",
    "s2.tool.facts_lookup": "⚡ Đang đối chiếu bảng Facts bổ trợ...",
    "s2.tool.graph_lookup": "🕸️ Đang tra cứu Đồ thị tri thức (Knowledge Graph)...",
    "s2.answer": "✨ Đang tổng hợp câu trả lời kèm trích dẫn...",
    "s1.guard.grounding": "✅ Đang kiểm chứng bám nguồn (Guardrail G2)...",
    "s2.retry": "🔄 Đang mở rộng phạm vi tìm kiếm để kiểm chứng lại...",
    "s1.guard.pii": "🛡️ Đang rà soát bảo vệ dữ liệu cá nhân (Guardrail G3)...",
}


# ---- Runtime state holder ----------------------------------------------------------------------
class PortalRuntime:
    """Thread-safe holder around the live `App`, TTL admin tokens, rate limiters, and session cleanup.

    IMPORTANT:
    - `self.lock` is ONLY held briefly for pointer swaps, ref-counting, and token mutations —
      NEVER held across LLM network calls, file uploads, reindexing, or concurrent chat requests.
    - `self.admin_write_lock` serializes destructive admin mutations (upload/reindex/metadata) without
      blocking student read/chat requests.
    - `use_app()` ref-counts active requests so `reload()` closes retired SQLite pools only after
      all in-flight requests on the old `App` finish.
    """

    def __init__(self, *, demo: bool = True, data_dir: Path | None = None, defer_init: bool = False):
        self.demo = demo
        self.override_data_dir = data_dir
        self.lock = threading.RLock()
        self.admin_write_lock = threading.RLock()
        self.token_ttl_s: float = max(60.0, float(os.environ.get("QUYCHENEU_ADMIN_TOKEN_TTL_HOURS", "12")) * 3600.0)
        self.session_ttl_hours: float = max(0.01, float(os.environ.get("QUYCHENEU_SESSION_TTL_HOURS", "12")))
        self.admin_tokens: dict[str, float] = {}  # token -> expires_at (unix epoch)
        self.login_limiter = _RateLimiter(
            max_hits=int(os.environ.get("QUYCHENEU_LOGIN_RATE_LIMIT", "10")),
            window_s=float(os.environ.get("QUYCHENEU_LOGIN_RATE_WINDOW_S", "300")),
        )
        self.chat_limiter = _RateLimiter(
            max_hits=int(os.environ.get("QUYCHENEU_CHAT_RATE_LIMIT", "40")),
            window_s=float(os.environ.get("QUYCHENEU_CHAT_RATE_WINDOW_S", "60")),
        )
        self.eval_state: dict[str, Any] = {
            "running": False,
            "started_at": None,
            "finished_at": None,
            "backend": None,
            "last_error": None,
        }
        max_workers = max(2, int(os.environ.get("QUYCHENEU_STREAM_WORKERS", "16")))
        self.stream_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="quycheneu-sse"
        )
        self._app: App | None = None
        self._app_refs: dict[int, tuple[App, int]] = {}
        self._retired_apps: set[int] = set()
        self._stop_cleanup = threading.Event()
        if not defer_init:
            self._init_app()
        self._start_cleanup_thread()

    def _build_settings(self) -> Settings:
        load_dotenv()
        kwargs: dict[str, Any] = {}
        if self.override_data_dir is not None:
            kwargs["data_dir"] = Path(self.override_data_dir)
            if not os.environ.get("QUYCHENEU_PASSPHRASE"):
                kwargs["passphrase"] = DEMO_PASSPHRASE
        elif self.demo:
            kwargs["data_dir"] = DEMO_DIR
            kwargs["passphrase"] = DEMO_PASSPHRASE
        s = Settings(**kwargs)
        # Automatically fall back to offline extractive if Ollama is unreachable or Cloud API key is missing
        if s.llm_backend == "ollama":
            ok, _ = ollama_status(s.llm_model, s.ollama_url, timeout=1.5)
            if not ok:
                s.llm_backend = "extractive"
        elif s.llm_backend in ("gemini", "groq") and not s.llm_api_key:
            s.llm_backend = "extractive"
        return s

    def _init_app(self) -> None:
        # Build and populate the new App outside `self.lock` so in-flight student requests don't stall on reload.
        s = self._build_settings()
        new_app = build_app(s)
        if not new_app.db.list_documents() and self.demo and DEMO_DOCS_DIR.exists():
            load_manifest(DEMO_DOCS_DIR, new_app)
        to_close: App | None = None
        with self.lock:
            old_app = self._app
            self._app = new_app
            self._app_refs[id(new_app)] = (new_app, 0)
            if old_app is not None:
                old_id = id(old_app)
                _, active_refs = self._app_refs.get(old_id, (old_app, 0))
                if active_refs <= 0:
                    self._app_refs.pop(old_id, None)
                    self._retired_apps.discard(old_id)
                    to_close = old_app
                else:
                    self._retired_apps.add(old_id)
        if to_close is not None:
            to_close.db.close()
        self._warm_ml_async(new_app)

    def _warm_ml_async(self, app: App) -> None:
        """Pre-load cached embedding & reranker weights on a background thread so the first query is fast."""
        if not (app.db._should_use_vectors() or app.db._should_use_reranker()):
            return
        if os.environ.get("QUYCHENEU_SKIP_ML_WARMUP", "").strip().lower() in ("1", "true", "yes"):
            return

        def _warm() -> None:
            try:
                if app.db._should_use_vectors():
                    app.db.vector_index._load_matrix()
                    app.db.vector_index._embed(["warmup"], is_query=True)
                if app.db._should_use_reranker():
                    app.db.reranker.score_pair("warmup", "warmup")
            except Exception:
                pass

        threading.Thread(target=_warm, daemon=True, name="quycheneu-ml-warmup").start()

    def reload(self) -> None:
        self._init_app()

    def ensure_initialized(self) -> App:
        with self.lock:
            if self._app is not None:
                return self._app
        self._init_app()
        with self.lock:
            assert self._app is not None
            return self._app

    def get_app(self) -> App:
        return self.ensure_initialized()

    @contextlib.contextmanager
    def use_app(self) -> Iterator[App]:
        """Acquire a ref-counted handle to the active `App`; guarantees `reload()` won't close DB mid-request."""
        app = self.ensure_initialized()
        app_id = id(app)
        with self.lock:
            # Re-read the active app under lock so we register a live ref atomically.
            assert self._app is not None
            app = self._app
            app_id = id(app)
            cur_app, refs = self._app_refs.get(app_id, (app, 0))
            self._app_refs[app_id] = (cur_app, refs + 1)
        try:
            yield app
        finally:
            to_close: App | None = None
            with self.lock:
                entry = self._app_refs.get(app_id)
                if entry is not None:
                    cur_app, refs = entry
                    next_refs = max(0, refs - 1)
                    if next_refs == 0 and app_id in self._retired_apps:
                        self._app_refs.pop(app_id, None)
                        self._retired_apps.discard(app_id)
                        to_close = cur_app
                    else:
                        self._app_refs[app_id] = (cur_app, next_refs)
            if to_close is not None:
                to_close.db.close()

    @property
    def app(self) -> App:
        return self.get_app()

    def shutdown(self) -> None:
        self._stop_cleanup.set()
        self.stream_pool.shutdown(wait=False, cancel_futures=True)
        with self.lock:
            apps = [a for a, _ in self._app_refs.values()]
            if self._app is not None and all(a is not self._app for a in apps):
                apps.append(self._app)
            self._app_refs.clear()
            self._retired_apps.clear()
            self._app = None
        for a in apps:
            try:
                a.db.close()
            except Exception:
                pass

    def issue_admin_token(self, ttl_s: float | None = None) -> str:
        tok = secrets.token_urlsafe(32)
        exp = time.time() + (self.token_ttl_s if ttl_s is None else ttl_s)
        with self.lock:
            self._purge_expired_tokens_locked()
            self.admin_tokens[tok] = exp
        return tok

    def _purge_expired_tokens_locked(self) -> None:
        now = time.time()
        expired = [t for t, exp in self.admin_tokens.items() if exp <= now]
        for t in expired:
            self.admin_tokens.pop(t, None)

    def check_admin_token(self, token: str | None) -> bool:
        if not token:
            return False
        with self.lock:
            exp = self.admin_tokens.get(token)
            if exp is None:
                return False
            if exp <= time.time():
                self.admin_tokens.pop(token, None)
                return False
            return True

    def revoke_admin_token(self, token: str | None) -> None:
        if not token:
            return
        with self.lock:
            self.admin_tokens.pop(token, None)

    def cleanup_orphaned_sessions(self, max_idle_hours: float | None = None, *,
                                  prune_records: bool = False) -> dict[str, Any]:
        ttl_h = self.session_ttl_hours if max_idle_hours is None else max_idle_hours
        with self.use_app() as app:
            stale_sids = app.db.stale_personal_sessions(ttl_h)
            cleaned_docs = 0
            for sid in stale_sids:
                cleaned_docs += app.orchestrator.end_session(sid)
            pruned_mem = app.orchestrator.prune_idle_sessions(max_idle_hours=ttl_h)
            if stale_sids:
                app.db.audit(
                    "orphan_session_cleanup",
                    f"purged {len(stale_sids)} idle session(s) / {cleaned_docs} personal doc(s) (ttl={ttl_h:.2f}h)",
                )
            if prune_records:
                max_traces = int(os.environ.get("QUYCHENEU_MAX_TRACES", "5000"))
                max_audit = int(os.environ.get("QUYCHENEU_MAX_AUDIT", "10000"))
                app.db.prune_old_records(max_traces=max_traces, max_audit=max_audit)
        return {
            "cleaned_sessions": len(stale_sids),
            "cleaned_docs": cleaned_docs,
            "pruned_memory_sessions": pruned_mem,
            "session_ids": stale_sids,
            "ttl_hours": ttl_h,
        }

    def _start_cleanup_thread(self) -> None:
        interval_s = max(30.0, float(os.environ.get("QUYCHENEU_CLEANUP_INTERVAL_S", "900")))

        def _loop() -> None:
            while not self._stop_cleanup.wait(interval_s):
                try:
                    if self._app is not None:
                        self.cleanup_orphaned_sessions(prune_records=True)
                except Exception:
                    pass

        threading.Thread(target=_loop, daemon=True, name="quycheneu-session-cleanup").start()


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return ""
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _safe_filename(name: str) -> str:
    cleaned = Path(name).name.strip()
    cleaned = cleaned.replace("\x00", "")
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    return cleaned


def create_app(*, demo: bool = True, data_dir: Path | None = None, defer_init: bool = False) -> FastAPI:
    runtime = PortalRuntime(demo=demo, data_dir=data_dir, defer_init=defer_init)

    @contextlib.asynccontextmanager
    async def _lifespan(_api: FastAPI):
        if defer_init:
            await run_in_threadpool(runtime.ensure_initialized)
        try:
            yield
        finally:
            runtime.shutdown()

    api = FastAPI(title="Học vụ NEU Portal", version="1.0.0", lifespan=_lifespan)
    api.state.runtime = runtime

    if STATIC_DIR.exists():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if PUBLIC_ASSETS_DIR.exists():
        api.mount("/assets", StaticFiles(directory=str(PUBLIC_ASSETS_DIR)), name="assets")

    def _extract_token(
        cookie_token: str | None = Cookie(default=None, alias=ADMIN_COOKIE),
        authorization: str | None = Header(default=None),
    ) -> str | None:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return cookie_token

    def require_admin(token: str | None = Depends(_extract_token)) -> str:
        if not runtime.check_admin_token(token):
            raise HTTPException(status_code=401, detail="Yêu cầu đăng nhập Quản trị viên (Admin).")
        return token  # type: ignore[return-value]

    # ---- Entry HTML ----------------------------------------------------------------------------
    def _asset_ver(filename: str) -> str:
        fp = STATIC_DIR / filename
        if not fp.exists():
            return "0"
        return hashlib.sha256(fp.read_bytes()).hexdigest()[:10]

    @api.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Học vụ NEU Portal: missing static/index.html</h1>", status_code=500)
        html = index_file.read_text(encoding="utf-8")
        html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={_asset_ver("styles.css")}"')
        html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={_asset_ver("app.js")}"')
        return HTMLResponse(
            html,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    # ---- Public / Student Endpoints ------------------------------------------------------------
    @api.get("/api/public/info")
    def public_info() -> dict[str, Any]:
        with runtime.use_app() as app:
            docs = app.db.list_documents()
            pages = app.db.conn.execute("SELECT COUNT(DISTINCT page) FROM chunks").fetchone()[0]
            cfg = Settings()
            active_backend = app.settings.llm_backend
            active_model = getattr(app.orchestrator.reasoner, "model", cfg.llm_model)
        if active_backend in ("gemini", "groq"):
            ok_ollama, ollama_msg = True, f"Cloud Free API ({active_backend}: {active_model})"
        elif cfg.llm_backend == "extractive":
            ok_ollama, ollama_msg = True, "Chế độ trích xuất nguyên văn Offline (0 LLM)"
        else:
            ok_ollama, ollama_msg = ollama_status(cfg.llm_model, cfg.ollama_url, timeout=1.0)
        return {
            "app_name": "Học vụ NEU Assistant",
            "total_documents": len(docs),
            "distinct_pages": pages,
            "active_backend": active_backend,
            "configured_backend": cfg.llm_backend,
            "llm_model": active_model,
            "ollama_ready": ok_ollama,
            "ollama_message": ollama_msg,
            "supported_extensions": sorted(SUPPORTED),
            "starter_questions": STARTER_QUESTIONS,
        }

    @api.get("/api/user/guide")
    def user_guide() -> dict[str, Any]:
        content = (
            USER_GUIDE_PATH.read_text(encoding="utf-8")
            if USER_GUIDE_PATH.exists()
            else "# Hướng dẫn sử dụng\nChưa có nội dung hướng dẫn."
        )
        with runtime.use_app() as app:
            docs = app.db.list_documents()
        status_counts: dict[str, int] = {}
        for d in docs:
            st = d["validity_status"] or "active"
            status_counts[st] = status_counts.get(st, 0) + 1
        contacts = [
            {
                "unit": c.unit,
                "emails": list(c.emails),
                "phones": list(c.phones),
                "website": c.website,
                "address": c.address,
                "source": c.source,
                "updated_at": c.updated_at,
            }
            for c in load_official_contacts()
        ]
        return {
            "markdown": content,
            "total_documents": len(docs),
            "status_counts": status_counts,
            "supported_extensions": sorted(SUPPORTED),
            "official_contacts": contacts,
        }

    def _build_chat_response(app: App, ans, session_id: str) -> dict[str, Any]:
        session_docs = app.db.list_documents(session_id=session_id)
        docs_by_title = {d["title"]: d for d in session_docs}

        download_url = None
        download_name = None
        if ans.attachment and ans.path == "S1":
            att = Path(ans.attachment)
            att_ok = att.exists() or (DEMO_DOCS_DIR / "library" / att.name).exists()
            if att_ok:
                for d in session_docs:
                    if Path(d["path"]).name == att.name or d["title"] == att.stem:
                        qs = f"?session_id={session_id}" if d["kind"] == "personal" else ""
                        download_url = f"/api/user/docs/{d['id']}/download{qs}"
                        download_name = att.name
                        break

        citation_links: list[dict[str, Any]] = []
        for cite in ans.citations:
            page_num: int | None = None
            base_title = cite
            if " p." in cite:
                left, right = cite.rsplit(" p.", 1)
                base_title = left.strip()
                m_p = re.match(r"(\d+)", right.strip())
                if m_p:
                    page_num = int(m_p.group(1))
            base_title = base_title.removesuffix(" (document)").strip()
            doc_row = docs_by_title.get(base_title)
            if doc_row is not None:
                qs = f"?session_id={session_id}" if doc_row["kind"] == "personal" else ""
                citation_links.append({
                    "label": cite,
                    "doc_id": int(doc_row["id"]),
                    "page": page_num or 1,
                    "download_url": f"/api/user/docs/{doc_row['id']}/download{qs}",
                    "filename": Path(doc_row["path"]).name,
                })
            else:
                citation_links.append({
                    "label": cite,
                    "doc_id": None,
                    "page": page_num,
                    "download_url": None,
                    "filename": None,
                })

        grounding_verdict = next((v for v in ans.guard_verdicts if v.guard == "grounding"), None)
        grounding_score = round(grounding_verdict.score, 3) if grounding_verdict is not None else None

        return {
            "text": ans.text,
            "citations": ans.citations,
            "citation_links": citation_links,
            "path": ans.path,
            "intent": ans.intent,
            "confidence": round(ans.confidence, 3),
            "grounding_score": grounding_score,
            "latency_ms": round(ans.latency_ms, 1),
            "llm_calls": ans.llm_calls,
            "trace_id": ans.trace_id,
            "resolved_question": ans.resolved_question,
            "version_note": ans.version_note,
            "download_url": download_url,
            "download_name": download_name,
            "steps": [
                {"name": st.name, "detail": st.detail, "ms": round(st.ms, 1)}
                for st in ans.trace
            ],
        }

    @api.post("/api/chat")
    def student_chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
        ok_rl, retry_s = runtime.chat_limiter.allow(_client_ip(request))
        if not ok_rl:
            raise HTTPException(
                status_code=429,
                detail=f"Bạn gửi câu hỏi quá nhanh. Vui lòng chờ {retry_s} giây rồi thử lại.",
            )
        q = payload.question.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
        # Lock-free ref-counted execution: NEVER hold runtime.lock during LLM calls!
        with runtime.use_app() as app:
            try:
                ans = app.orchestrator.handle(q, session_id=payload.session_id)
            except LLMUnavailableError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return _build_chat_response(app, ans, payload.session_id)

    @api.post("/api/chat/stream")
    async def student_chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        ok_rl, retry_s = runtime.chat_limiter.allow(_client_ip(request))
        if not ok_rl:
            raise HTTPException(
                status_code=429,
                detail=f"Bạn gửi câu hỏi quá nhanh. Vui lòng chờ {retry_s} giây rồi thử lại.",
            )
        q = payload.question.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

        loop = asyncio.get_running_loop()
        ev_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        cancelled = threading.Event()

        def _push(item: tuple[str, Any] | None) -> None:
            if cancelled.is_set() and item is not None:
                return
            try:
                loop.call_soon_threadsafe(ev_queue.put_nowait, item)
            except RuntimeError:
                pass

        def _on_event(phase: str, name: str, detail: str) -> None:
            if phase == "start" and not cancelled.is_set():
                label = _STAGE_LABELS.get(name)
                if label:
                    _push(("status", {"stage": name, "message": label}))

        def _on_token(delta: str) -> None:
            if delta and not cancelled.is_set():
                _push(("token", {"delta": delta}))

        def _worker() -> None:
            try:
                with runtime.use_app() as app:
                    ans = app.orchestrator.handle(
                        q,
                        session_id=payload.session_id,
                        on_event=_on_event,
                        on_token=_on_token,
                    )
                    if not cancelled.is_set():
                        _push(("done", _build_chat_response(app, ans, payload.session_id)))
            except LLMUnavailableError as exc:
                _push(("error", {"detail": str(exc)}))
            except Exception as exc:
                _push(("error", {"detail": f"Lỗi xử lý câu hỏi: {exc}"}))
            finally:
                _push(None)

        runtime.stream_pool.submit(_worker)

        async def _sse_gen():
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(ev_queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            cancelled.set()
                            break
                        continue
                    if item is None:
                        break
                    ev_type, data = item
                    yield f"event: {ev_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                cancelled.set()

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @api.post("/api/chat/feedback")
    def student_feedback(payload: FeedbackRequest) -> dict[str, Any]:
        if payload.rating not in (-1, 1):
            raise HTTPException(status_code=400, detail="Giá trị đánh giá phải là 1 (👍) hoặc -1 (👎).")
        with runtime.use_app() as app:
            tr = app.db.get_trace(payload.trace_id)
            q_txt = tr["question"] if tr is not None else ""
            a_txt = (tr["answer"] if tr is not None and "answer" in tr.keys() else "") or ""
            fb_id = app.db.add_feedback(
                payload.trace_id,
                payload.rating,
                comment=payload.comment,
                session_id=payload.session_id,
                question=q_txt,
                answer=a_txt,
            )
            app.db.audit(
                "feedback",
                f"trace={payload.trace_id[:12]} rating={'+1' if payload.rating > 0 else '-1'}"
                + (f" comment={payload.comment[:60]!r}" if payload.comment.strip() else ""),
            )
            summary = app.db.feedback_summary()
        return {"ok": True, "id": fb_id, "summary": summary}

    @api.get("/api/user/docs/{doc_id}/preview")
    def preview_document_page(
        doc_id: int,
        page: int = Query(default=1, ge=1),
        session_id: str = Query(default=""),
        q: str = Query(default=""),
    ) -> dict[str, Any]:
        with runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None or not doc["active"]:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            if doc["kind"] == "personal" and (not session_id or doc["session_id"] != session_id):
                raise HTTPException(status_code=403, detail="Không có quyền xem trước tài liệu của phiên khác.")
            total_pages = app.db.get_doc_page_count(doc_id)
            clamped_page = max(1, min(page, total_pages))
            rows = app.db.get_page_chunks(doc_id, clamped_page)
        qs = f"?session_id={session_id}" if doc["kind"] == "personal" else ""
        return {
            "doc_id": doc_id,
            "title": doc["title"],
            "filename": Path(doc["path"]).name,
            "doc_number": doc["doc_number"] or "",
            "effective_date": doc["effective_date"] or "",
            "audience": doc["audience"] or "Đại học chính quy",
            "validity_status": doc["validity_status"] or "active",
            "validity_label": VALIDITY_LABELS.get(doc["validity_status"] or "active", doc["validity_status"] or "active"),
            "page": clamped_page,
            "total_pages": total_pages,
            "download_url": f"/api/user/docs/{doc_id}/download{qs}",
            "chunks": [
                {"id": r["id"], "page": r["page"], "topic": r["topic"] or "", "text": r["text"]}
                for r in rows
            ],
            "query": q,
        }

    @api.post("/api/chat/upload")
    async def student_upload_personal(
        file: UploadFile = File(...),
        session_id: str = Form("web-default"),
    ) -> dict[str, Any]:
        fname = _safe_filename(file.filename or "upload.txt")
        suffix = Path(fname).suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{suffix}' chưa được hỗ trợ. Hỗ trợ: {', '.join(sorted(SUPPORTED))}.",
            )
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Tệp tải lên đang rỗng.")
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Tệp vượt quá giới hạn 25 MB.")

        def _do_personal_ingest():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / fname
                tmp_path.write_bytes(raw)
                with runtime.use_app() as app:
                    try:
                        return ingest_file(
                            tmp_path,
                            app.db,
                            app.vault,
                            kind="personal",
                            session_id=session_id,
                            title=Path(fname).stem,
                        )
                    except (UnsupportedFileError, VaultLockedError) as exc:
                        raise HTTPException(status_code=400, detail=str(exc)) from exc

        res = await run_in_threadpool(_do_personal_ingest)
        return {
            "doc_id": res.doc_id,
            "title": res.title,
            "filename": fname,
            "chunks": res.chunks,
            "facts": res.facts,
            "duplicate": res.duplicate,
            "session_id": session_id,
            "encrypted": res.sensitive,
        }

    @api.get("/api/chat/files")
    def student_list_session_files(session_id: str = Query(...)) -> dict[str, Any]:
        with runtime.use_app() as app:
            rows = app.db.conn.execute(
                "SELECT id, title, path, doc_type, created_at FROM documents "
                "WHERE active = 1 AND kind = 'personal' AND session_id = ? ORDER BY id DESC",
                (session_id,),
            ).fetchall()
        return {
            "files": [
                {
                    "id": r["id"],
                    "title": r["title"],
                    "filename": Path(r["path"]).name,
                    "doc_type": r["doc_type"],
                    "created_at": _fmt_ts(r["created_at"]),
                }
                for r in rows
            ]
        }

    @api.post("/api/chat/reset")
    def student_reset_session(payload: SessionResetRequest) -> dict[str, Any]:
        with runtime.use_app() as app:
            deactivated = app.orchestrator.end_session(payload.session_id)
        return {"ok": True, "deactivated_personal_docs": deactivated}

    @api.get("/api/user/docs/{doc_id}/download")
    def download_document(doc_id: int, session_id: str = Query(default="")) -> Response:
        with runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None or not doc["active"]:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            if doc["kind"] == "personal":
                if not session_id or doc["session_id"] != session_id:
                    raise HTTPException(status_code=403, detail="Không có quyền truy cập tài liệu phiên khác.")
                if not doc["vault_file"]:
                    raise HTTPException(status_code=404, detail="Tệp đã bị vô hiệu hóa.")
                data = app.vault.get(doc["vault_file"])
                fname = f"{doc['title']}{Path(doc['path']).suffix}"
                return StreamingResponse(
                    io.BytesIO(data),
                    media_type="application/octet-stream",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(fname)}"},
                )
        p = Path(doc["path"])
        if not p.exists():
            fname_fallback = str(doc["path"]).replace("\\", "/").rsplit("/", 1)[-1]
            candidate = DEMO_DOCS_DIR / "library" / fname_fallback
            if candidate.exists():
                p = candidate
        if not p.exists():
            raise HTTPException(status_code=404, detail="Tệp gốc không còn tồn tại trên máy chủ.")
        return FileResponse(path=str(p), filename=p.name)

    # ---- Admin Authentication ------------------------------------------------------------------
    @api.post("/api/admin/login")
    def admin_login(payload: AdminLoginRequest, request: Request, response: Response) -> dict[str, Any]:
        ip = _client_ip(request)
        ok_rl, retry_s = runtime.login_limiter.allow(ip)
        if not ok_rl:
            with runtime.use_app() as app:
                app.db.audit("admin_login_rate_limited", f"blocked brute-force login from ip={ip}")
            raise HTTPException(
                status_code=429,
                detail=f"Quá nhiều lần đăng nhập sai. Vui lòng thử lại sau {retry_s} giây.",
            )
        expected = Settings().admin_password
        if not hmac.compare_digest(payload.password, expected):
            raise HTTPException(status_code=401, detail="Mật khẩu Quản trị viên không đúng.")
        token = runtime.issue_admin_token()
        response.set_cookie(
            key=ADMIN_COOKIE,
            value=token,
            httponly=True,
            secure=_is_https_request(request),
            samesite="lax",
            max_age=int(runtime.token_ttl_s),
        )
        return {"authenticated": True, "token": token, "ttl_seconds": int(runtime.token_ttl_s)}

    @api.post("/api/admin/logout")
    def admin_logout(response: Response, token: str | None = Depends(_extract_token)) -> dict[str, Any]:
        runtime.revoke_admin_token(token)
        response.delete_cookie(ADMIN_COOKIE)
        return {"authenticated": False}

    @api.get("/api/admin/me")
    def admin_me(token: str | None = Depends(_extract_token)) -> dict[str, Any]:
        return {"authenticated": runtime.check_admin_token(token)}

    # ---- Admin: Overview & Settings (MVP 6 Pillars + .env sync) --------------------------------
    @api.get("/api/admin/overview")
    def admin_overview(_: str = Depends(require_admin)) -> dict[str, Any]:
        cfg = Settings()
        provider_keys = {
            "groq": bool(resolve_api_key("groq")),
            "gemini": bool(resolve_api_key("gemini")),
        }
        with runtime.use_app() as app:
            active_backend = app.settings.llm_backend
            active_model = getattr(app.orchestrator.reasoner, "model", cfg.llm_model)
            docs = app.db.list_documents()
            chunks_row = app.db.conn.execute(
                "SELECT COUNT(*) AS cnt, COUNT(DISTINCT page) AS pages FROM chunks"
            ).fetchone()
            facts_cnt = int(
                app.db.conn.execute(
                    "SELECT COUNT(*) FROM facts f JOIN documents d ON d.id = f.doc_id "
                    "WHERE d.active = 1 AND d.session_id IS NULL"
                ).fetchone()[0]
            )
            t_stats = app.db.trace_stats()
            audit_cnt = app.db.conn.execute("SELECT COUNT(*) FROM audit").fetchone()[0]
            kg_counts = KnowledgeGraph(app.db).counts()
            data_dir_str = str(app.settings.data_dir)

        if active_backend in ("gemini", "groq"):
            ok_llm = True
            backups = [p.upper() for p, ok in provider_keys.items() if ok and p != active_backend]
            backup_note = f" · Dự phòng: {', '.join(backups)}" if backups else ""
            llm_msg = f"Cloud API sẵn sàng ({active_backend}: {active_model}){backup_note}"
        elif cfg.llm_backend == "ollama":
            ok_llm, llm_msg = ollama_status(cfg.llm_model, cfg.ollama_url, timeout=1.5)
        else:
            ok_llm, llm_msg = True, "Chế độ trích xuất nguyên văn Offline (0 LLM)"

        total_t = int(t_stats["total"])
        s1_t = int(t_stats["s1"])
        s2_t = int(t_stats["s2"])
        blk_t = int(t_stats["blocked"])
        p50 = float(t_stats["p50_ms"])

        eval_summary = None
        summary_path = EVAL_RESULTS_DIR / "summary.json"
        if summary_path.exists():
            try:
                raw_eval = json.loads(summary_path.read_text(encoding="utf-8"))
                eval_summary = next((x for x in raw_eval if x.get("system") == "s1_s2_ours"), raw_eval[0] if raw_eval else None)
            except Exception:
                eval_summary = None

        contacts_cnt = len(load_official_contacts())

        return {
            "pillars": {
                "model": {
                    "configured_backend": cfg.llm_backend,
                    "active_backend": active_backend,
                    "llm_model": active_model,
                    "ollama_url": cfg.ollama_url,
                    "ollama_ready": ok_llm,
                    "ollama_message": llm_msg,
                    "provider_keys": provider_keys,
                },
                "workflow_agent": {
                    "engine": "System 1 (Rules + Facts + Memory) → System 2 (LangGraph Agent)",
                    "tau_fast": cfg.tau_fast,
                    "top_k": cfg.top_k,
                    "memory_turns": cfg.memory_turns,
                    "max_agent_steps": cfg.max_agent_steps,
                    "agent_tools": cfg.agent_tools,
                    "s1_share_live": round(s1_t / total_t, 3) if total_t else 0.0,
                },
                "rag_layer": {
                    "documents": len(docs),
                    "chunks": chunks_row["cnt"],
                    "distinct_pages": chunks_row["pages"],
                    "facts": facts_cnt,
                    "knowledge_graph": kg_counts,
                    "supported_formats": sorted(SUPPORTED),
                },
                "observability": {
                    "total_traces": total_t,
                    "s1_count": s1_t,
                    "s2_count": s2_t,
                    "blocked_count": blk_t,
                    "p50_ms": p50,
                    "audit_events": audit_cnt,
                    "tracing_mode": cfg.tracing,
                },
                "evals": eval_summary,
                "guardrails": {
                    "g1_input": "Chặn Prompt Injection & trích xuất trái phép",
                    "g2_grounding": cfg.grounding,
                    "g2_policy": cfg.grounding_policy,
                    "g2_tau": cfg.tau_grounding,
                    "g3_contacts_count": contacts_cnt,
                    "g3_pii_patterns": list(PII_PATTERNS.keys()),
                    "blocked_total": blk_t,
                },
            },
            "settings": {
                "llm_backend": cfg.llm_backend,
                "llm_model": cfg.llm_model,
                "ollama_url": cfg.ollama_url,
                "tau_fast": cfg.tau_fast,
                "top_k": cfg.top_k,
                "memory_turns": cfg.memory_turns,
                "grounding": cfg.grounding,
                "grounding_policy": cfg.grounding_policy,
                "tau_grounding": cfg.tau_grounding,
                "allow_work_emails": cfg.allow_work_emails,
            },
            "provider_models": PROVIDER_MODELS,
            "provider_keys": provider_keys,
            "data_dir": data_dir_str,
        }

    @api.post("/api/admin/settings")
    def admin_update_settings(payload: SettingsUpdateRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        updates: dict[str, str] = {}
        target_backend = payload.llm_backend if payload.llm_backend in {"ollama", "gemini", "groq", "extractive"} else Settings().llm_backend
        if payload.llm_backend in {"ollama", "gemini", "groq", "extractive"}:
            updates["QUYCHENEU_LLM"] = payload.llm_backend
        if payload.llm_model is not None:
            raw_model = payload.llm_model.strip()
            if target_backend == "groq":
                updates["QUYCHENEU_LLM_MODEL"] = _resolve_cloud_model(raw_model, DEFAULT_GROQ_MODEL, provider="groq")
            elif target_backend == "gemini":
                updates["QUYCHENEU_LLM_MODEL"] = _resolve_cloud_model(raw_model, DEFAULT_GEMINI_MODEL, provider="gemini")
            elif target_backend == "extractive":
                updates["QUYCHENEU_LLM_MODEL"] = "extractive"
            elif raw_model:
                updates["QUYCHENEU_LLM_MODEL"] = raw_model
        if payload.ollama_url is not None and payload.ollama_url.strip():
            updates["QUYCHENEU_OLLAMA_URL"] = payload.ollama_url.strip()
        if payload.tau_fast is not None:
            updates["QUYCHENEU_TAU_FAST"] = str(max(0.1, min(1.0, payload.tau_fast)))
        if payload.top_k is not None:
            updates["QUYCHENEU_TOP_K"] = str(max(1, min(20, payload.top_k)))
        if payload.memory_turns is not None:
            updates["QUYCHENEU_MEMORY_TURNS"] = str(max(1, min(20, payload.memory_turns)))
        if payload.grounding in {"auto", "lexical", "combined", "embedding", "nli", "hybrid"}:
            updates["QUYCHENEU_GROUNDING"] = payload.grounding
        if payload.grounding_policy in {"trim", "abstain", "adaptive"}:
            updates["QUYCHENEU_GROUNDING_POLICY"] = payload.grounding_policy
        if payload.tau_grounding is not None:
            updates["QUYCHENEU_TAU_GROUNDING"] = str(max(0.0, min(1.0, payload.tau_grounding)))
        if payload.allow_work_emails is not None:
            updates["QUYCHENEU_ALLOW_WORK_EMAILS"] = "1" if payload.allow_work_emails else "0"
        if payload.admin_password is not None and len(payload.admin_password.strip()) >= 4:
            updates["QUYCHENEU_ADMIN_PASSWORD"] = payload.admin_password.strip()

        if not updates:
            raise HTTPException(status_code=400, detail="Không có tham số hợp lệ để cập nhật.")

        with runtime.admin_write_lock:
            env_path = save_env_updates(updates)
            runtime.reload()
            with runtime.use_app() as app:
                app.db.audit("admin_settings", f"updated {', '.join(sorted(updates.keys()))} in .env")
        return {"ok": True, "updated": sorted(updates.keys()), "env_file": str(env_path)}

    # ---- Admin: Documents CRUD (synced to evals/data/demo_docs/library & manifest.json) --------
    @api.get("/api/admin/documents")
    def admin_list_documents(
        search: str = Query(default=""),
        status: str = Query(default=""),
        _: str = Depends(require_admin),
    ) -> dict[str, Any]:
        with runtime.use_app() as app:
            rows = app.db.conn.execute(
                "SELECT d.*, "
                "(SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count, "
                "(SELECT MAX(c.page) FROM chunks c WHERE c.doc_id = d.id) AS max_page, "
                "(SELECT COUNT(*) FROM facts f WHERE f.doc_id = d.id) AS fact_count "
                "FROM documents d WHERE d.active = 1 AND d.kind = 'library' ORDER BY d.id"
            ).fetchall()
        out = []
        s_low = search.strip().lower()
        for r in rows:
            if status and (r["validity_status"] or "active") != status:
                continue
            if s_low and s_low not in (
                f"{r['title']} {r['doc_number'] or ''} {r['audience'] or ''} {r['related_doc'] or ''}".lower()
            ):
                continue
            c_from, c_to = r["cohort_from"], r["cohort_to"]
            cohort_label = (
                f"K{c_from}–K{c_to}" if (c_from and c_to and c_to < 90)
                else (f"K{c_from}+" if c_from else "Tất cả")
            )
            out.append({
                "id": r["id"],
                "title": r["title"],
                "filename": Path(r["path"]).name,
                "doc_type": r["doc_type"],
                "course": r["course"] or "Quy chế",
                "doc_number": r["doc_number"] or "",
                "issued_date": r["issued_date"] or "",
                "effective_date": r["effective_date"] or "",
                "audience": r["audience"] or "",
                "cohort_from": c_from,
                "cohort_to": c_to,
                "cohort_label": cohort_label,
                "validity_status": r["validity_status"] or "active",
                "validity_label": VALIDITY_LABELS.get(r["validity_status"] or "active", r["validity_status"] or "active"),
                "relation_type": r["relation_type"] or "",
                "related_doc": r["related_doc"] or "",
                "chunks": r["chunk_count"] or 0,
                "pages": r["max_page"] or 1,
                "facts": r["fact_count"] or 0,
                "created_at": _fmt_ts(r["created_at"]),
            })
        return {"documents": out, "total": len(out)}

    @api.post("/api/admin/documents/upload")
    async def admin_upload_document(
        file: UploadFile = File(...),
        course: str = Form("Quy chế"),
        doc_number: str = Form(""),
        issued_date: str = Form(""),
        effective_date: str = Form(""),
        audience: str = Form(""),
        cohort_from: str = Form(""),
        cohort_to: str = Form(""),
        validity_status: str = Form(""),
        relation_type: str = Form(""),
        related_doc: str = Form(""),
        replace_existing: bool = Form(True),
        _: str = Depends(require_admin),
    ) -> dict[str, Any]:
        fname = _safe_filename(file.filename or "document.docx")
        suffix = Path(fname).suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{suffix}' chưa được hỗ trợ. Hỗ trợ: {', '.join(sorted(SUPPORTED))}.",
            )
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Tệp tải lên đang rỗng.")

        def _do_admin_upload() -> dict[str, Any]:
            dest_dir = DEMO_DOCS_DIR / "library"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / fname
            dest_file.write_bytes(raw)
            register_in_manifest(dest_file, DEMO_DOCS_DIR, course=course, kind="library")

            stem = dest_file.stem
            has_custom_meta = any(
                v.strip()
                for v in (doc_number, issued_date, effective_date, audience, cohort_from, cohort_to, validity_status, relation_type, related_doc)
            )
            if has_custom_meta:
                base_vm = extract_version_metadata(stem)
                custom_vm = VersionMetadata(
                    doc_number=doc_number.strip() or base_vm.doc_number,
                    issued_date=issued_date.strip() or base_vm.issued_date,
                    effective_date=effective_date.strip() or issued_date.strip() or base_vm.effective_date,
                    audience=audience.strip() or base_vm.audience,
                    cohort_from=int(cohort_from) if cohort_from.strip().isdigit() else base_vm.cohort_from,
                    cohort_to=int(cohort_to) if cohort_to.strip().isdigit() else base_vm.cohort_to,
                    validity_status=validity_status.strip() or base_vm.validity_status,
                    relation_type=relation_type.strip() or base_vm.relation_type,
                    related_doc=related_doc.strip() or base_vm.related_doc,
                    note=base_vm.note,
                )
                save_version_override(stem, custom_vm)

            with runtime.admin_write_lock, runtime.use_app() as app:
                if replace_existing:
                    existing_rows = app.db.conn.execute(
                        "SELECT id FROM documents WHERE title = ? AND kind = 'library'", (stem,)
                    ).fetchall()
                    for er in existing_rows:
                        app.db.delete_document(er["id"])
                try:
                    res = ingest_file(dest_file, app.db, app.vault, course=course, kind="library")
                except (UnsupportedFileError, VaultLockedError) as exc:
                    unregister_from_manifest(fname, DEMO_DOCS_DIR, kind="library")
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

                # Mirror into sibling `.quycheneu/data` DB if running in demo mode
                data_db = DEMO_DIR.parent / "data"
                if runtime.demo and (data_db / "quycheneu.db").exists() and runtime.override_data_dir is None:
                    try:
                        mirror = build_app(Settings(data_dir=data_db, passphrase=DEMO_PASSPHRASE))
                        for er in mirror.db.conn.execute(
                            "SELECT id FROM documents WHERE title = ? AND kind = 'library'", (stem,)
                        ).fetchall():
                            mirror.db.delete_document(er["id"])
                        ingest_file(dest_file, mirror.db, mirror.vault, course=course, kind="library")
                        mirror.db.close()
                    except Exception:
                        pass

                max_p = app.db.conn.execute(
                    "SELECT MAX(page) FROM chunks WHERE doc_id = ?", (res.doc_id,)
                ).fetchone()[0] or 1
                contact_scan = inspect_document_contacts(parse(dest_file))
                app.db.audit("admin_upload", f"uploaded {fname} -> {res.chunks} chunks, {max_p} pages, {res.facts} facts")

            return {
                "ok": True,
                "doc_id": res.doc_id,
                "title": res.title,
                "filename": fname,
                "chunks": res.chunks,
                "pages": max_p,
                "facts": res.facts,
                "duplicate": res.duplicate,
                "saved_to_repo": str(dest_file.relative_to(REPO_ROOT)),
                "contact_scan": contact_scan,
            }

        return await run_in_threadpool(_do_admin_upload)

    def _resolve_library_file(doc_row) -> Path:
        p = Path(doc_row["path"])
        if p.exists():
            return p
        candidate = DEMO_DOCS_DIR / "library" / p.name
        if candidate.exists():
            return candidate
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp gốc của văn bản để quét liên hệ.")

    @api.get("/api/admin/documents/{doc_id}/contacts-scan")
    def admin_scan_document_contacts(doc_id: int, _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None or not doc["active"]:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            file_path = _resolve_library_file(doc)
        scan = inspect_document_contacts(parse(file_path))
        return {
            "doc_id": doc_id,
            "title": doc["title"],
            "filename": file_path.name,
            "contact_scan": scan,
        }

    @api.post("/api/admin/documents/{doc_id}/approve-contacts")
    def admin_approve_document_contacts(
        doc_id: int, payload: ApproveDocContactsRequest, _: str = Depends(require_admin)
    ) -> dict[str, Any]:
        new_emails = [e.strip() for e in payload.emails if e.strip()]
        new_phones = [ph.strip() for ph in payload.phones if ph.strip()]
        if not new_emails and not new_phones:
            raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất một email hoặc số điện thoại để duyệt.")

        p_contacts = default_contacts_path()
        items = json.loads(p_contacts.read_text(encoding="utf-8")) if p_contacts.exists() else []

        with runtime.admin_write_lock, runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None or not doc["active"]:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            file_path = _resolve_library_file(doc)
            doc_title = doc["title"]
            doc_course = doc["course"] or "Quy chế"
            doc_semester = doc["semester"]
            doc_source = payload.source.strip() or f"Văn bản {doc['doc_number'] or doc_title}"

            if payload.merge_unit_index is not None:
                if payload.merge_unit_index < 0 or payload.merge_unit_index >= len(items):
                    raise HTTPException(status_code=404, detail="Không tìm thấy đơn vị đã chọn để gộp.")
                target_unit = items[payload.merge_unit_index]
                existing_e = {e.lower() for e in target_unit.get("emails", [])}
                for e in new_emails:
                    if e.lower() not in existing_e:
                        target_unit.setdefault("emails", []).append(e)
                        existing_e.add(e.lower())
                existing_p = {ph.replace(" ", "").replace(".", "").replace("-", "") for ph in target_unit.get("phones", [])}
                for ph in new_phones:
                    norm_ph = ph.replace(" ", "").replace(".", "").replace("-", "")
                    if norm_ph not in existing_p:
                        target_unit.setdefault("phones", []).append(ph)
                        existing_p.add(norm_ph)
                target_unit["updated_at"] = dt.date.today().isoformat()
                unit_label = target_unit["unit"]
            else:
                unit_name = payload.unit.strip()
                if len(unit_name) < 2:
                    raise HTTPException(status_code=400, detail="Vui lòng chọn đơn vị có sẵn hoặc nhập tên đơn vị mới.")
                new_entry = {
                    "unit": unit_name,
                    "emails": new_emails,
                    "phones": new_phones,
                    "website": payload.website.strip(),
                    "address": payload.address.strip(),
                    "source": doc_source,
                    "updated_at": dt.date.today().isoformat(),
                }
                items.append(new_entry)
                unit_label = unit_name

            saved_path = save_official_contacts(items, p_contacts)

            # Re-index this single document so newly approved hotlines/emails become visible immediately
            app.db.delete_document(doc_id)
            res = ingest_file(file_path, app.db, app.vault, course=doc_course, semester=doc_semester, kind="library")

            # Mirror re-index into `.quycheneu/data` if running demo mode
            data_db = DEMO_DIR.parent / "data"
            if runtime.demo and (data_db / "quycheneu.db").exists() and runtime.override_data_dir is None:
                try:
                    mirror = build_app(Settings(data_dir=data_db, passphrase=DEMO_PASSPHRASE))
                    for er in mirror.db.conn.execute(
                        "SELECT id FROM documents WHERE title = ? AND kind = 'library'", (doc_title,)
                    ).fetchall():
                        mirror.db.delete_document(er["id"])
                    ingest_file(file_path, mirror.db, mirror.vault, course=doc_course, semester=doc_semester, kind="library")
                    mirror.db.close()
                except Exception:
                    pass

            fresh_scan = inspect_document_contacts(parse(file_path))
            app.db.audit(
                "admin_approve_contacts",
                f"approved {len(new_emails)} email(s), {len(new_phones)} phone(s) for '{unit_label}' from {file_path.name}",
            )

        return {
            "ok": True,
            "new_doc_id": res.doc_id,
            "unit": unit_label,
            "approved_emails": new_emails,
            "approved_phones": new_phones,
            "contacts_file": str(saved_path.relative_to(REPO_ROOT)),
            "contact_scan": fresh_scan,
        }

    @api.put("/api/admin/documents/{doc_id}/metadata")
    def admin_update_doc_metadata(
        doc_id: int, payload: DocMetadataRequest, _: str = Depends(require_admin)
    ) -> dict[str, Any]:
        with runtime.admin_write_lock, runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            vm = VersionMetadata(
                doc_number=payload.doc_number.strip(),
                issued_date=payload.issued_date.strip(),
                effective_date=payload.effective_date.strip() or payload.issued_date.strip(),
                audience=payload.audience.strip() or "Đại học chính quy",
                cohort_from=payload.cohort_from,
                cohort_to=payload.cohort_to,
                validity_status=payload.validity_status if payload.validity_status in VALIDITY_LABELS else "active",
                relation_type=payload.relation_type.strip(),
                related_doc=payload.related_doc.strip(),
                note=payload.note.strip(),
            )
            override_file = save_version_override(doc["title"], vm)
            app.db.update_document_metadata(
                doc_id,
                doc_number=vm.doc_number,
                issued_date=vm.issued_date,
                effective_date=vm.effective_date,
                audience=vm.audience,
                cohort_from=vm.cohort_from,
                cohort_to=vm.cohort_to,
                validity_status=vm.validity_status,
                relation_type=vm.relation_type,
                related_doc=vm.related_doc,
            )
            KnowledgeGraph(app.db).rebuild()
            app.db.audit("admin_metadata", f"updated version metadata for {doc['title']} -> {vm.doc_number}")
        return {"ok": True, "title": doc["title"], "override_file": str(override_file.relative_to(REPO_ROOT))}

    @api.delete("/api/admin/documents/{doc_id}")
    def admin_delete_document(doc_id: int, _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.admin_write_lock, runtime.use_app() as app:
            doc = app.db.get_document(doc_id)
            if doc is None:
                raise HTTPException(status_code=404, detail="Không tìm thấy văn bản.")
            title = doc["title"]
            fname = Path(doc["path"]).name
            app.db.delete_document(doc_id)
            unregister_from_manifest(fname, DEMO_DOCS_DIR, kind=doc["kind"] or "library")
            delete_version_override(title)
            KnowledgeGraph(app.db).rebuild()
            app.db.audit("admin_delete", f"deleted {fname} (doc_id={doc_id}) from DB and repo library")
        return {"ok": True, "deleted": fname}

    @api.post("/api/admin/documents/reindex")
    def admin_reindex_documents(_: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.admin_write_lock, runtime.use_app() as app:
            # Preserve traces and audit history while rebuilding library documents cleanly
            with app.db._write_lock:
                app.db.conn.execute("DELETE FROM documents WHERE kind = 'library'")
                app.db.conn.commit()
            results = load_manifest(DEMO_DOCS_DIR, app)
            pages = app.db.conn.execute("SELECT COUNT(DISTINCT page) FROM chunks").fetchone()[0]
            app.db.audit("admin_reindex", f"re-indexed {len(results)} library documents ({pages} distinct pages)")
        return {"ok": True, "documents": len(results), "distinct_pages": pages}

    # ---- Admin: Traces & Audit (Observability) -------------------------------------------------
    @api.get("/api/admin/traces")
    def admin_list_traces(
        limit: int = Query(default=100, ge=1, le=500),
        search: str = Query(default=""),
        path_filter: str = Query(default=""),
        intent_filter: str = Query(default=""),
        _: str = Depends(require_admin),
    ) -> dict[str, Any]:
        with runtime.use_app() as app:
            rows = app.db.conn.execute(
                "SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit * 3,)
            ).fetchall()
        s_low = search.strip().lower()
        items = []
        for r in rows:
            if path_filter and r["path"] != path_filter:
                continue
            if intent_filter and r["intent"] != intent_filter:
                continue
            if s_low and s_low not in r["question"].lower() and s_low not in r["trace_id"].lower():
                continue
            steps = json.loads(r["steps"]) if r["steps"] else []
            items.append({
                "trace_id": r["trace_id"],
                "time": _fmt_ts(r["ts"]),
                "ts": r["ts"],
                "question": r["question"],
                "path": r["path"],
                "intent": r["intent"],
                "confidence": round(float(r["confidence"]), 3),
                "latency_ms": round(float(r["latency_ms"]), 1),
                "llm_calls": r["llm_calls"],
                "llm_tokens": r["llm_tokens"],
                "step_count": len(steps),
            })
            if len(items) >= limit:
                break

        lats = [it["latency_ms"] for it in items]
        return {
            "traces": items,
            "stats": {
                "total": len(items),
                "s1": sum(1 for it in items if it["path"] == "S1"),
                "s2": sum(1 for it in items if it["path"] == "S2"),
                "blocked": sum(1 for it in items if it["path"] == "BLOCKED"),
                "p50_ms": round(statistics.median(lats), 1) if lats else 0.0,
            },
        }

    @api.get("/api/admin/traces/export.csv")
    def admin_export_traces_csv(_: str = Depends(require_admin)) -> StreamingResponse:
        def _csv_stream():
            with runtime.use_app() as app:
                cur = app.db.conn.execute(
                    "SELECT trace_id, ts, path, intent, confidence, latency_ms, llm_calls, llm_tokens, question "
                    "FROM traces ORDER BY ts DESC"
                )
                buf = io.StringIO()
                buf.write("\ufeff")  # UTF-8 BOM for clean Vietnamese display in Excel
                writer = csv.writer(buf)
                writer.writerow(["trace_id", "time", "path", "intent", "confidence", "latency_ms", "llm_calls", "llm_tokens", "question"])
                yield buf.getvalue().encode("utf-8")
                while True:
                    batch = cur.fetchmany(250)
                    if not batch:
                        break
                    chunk_buf = io.StringIO()
                    chunk_writer = csv.writer(chunk_buf)
                    for r in batch:
                        chunk_writer.writerow([
                            r["trace_id"],
                            _fmt_ts(r["ts"]),
                            r["path"],
                            r["intent"],
                            round(float(r["confidence"]), 3),
                            round(float(r["latency_ms"]), 1),
                            r["llm_calls"],
                            r["llm_tokens"],
                            r["question"],
                        ])
                    yield chunk_buf.getvalue().encode("utf-8")

        return StreamingResponse(
            _csv_stream(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=quycheneu_lich_su_cau_hoi.csv"},
        )

    @api.get("/api/admin/traces/{trace_id}")
    def admin_trace_detail(trace_id: str, _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.use_app() as app:
            r = app.db.get_trace(trace_id)
        if r is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy mã trace.")
        return {
            "trace_id": r["trace_id"],
            "time": _fmt_ts(r["ts"]),
            "question": r["question"],
            "path": r["path"],
            "intent": r["intent"],
            "confidence": round(float(r["confidence"]), 3),
            "latency_ms": round(float(r["latency_ms"]), 1),
            "llm_calls": r["llm_calls"],
            "llm_tokens": r["llm_tokens"],
            "steps": json.loads(r["steps"]) if r["steps"] else [],
        }

    @api.get("/api/admin/audit")
    def admin_audit(limit: int = Query(default=100, ge=1, le=500), _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.use_app() as app:
            rows = app.db.audit_log(limit)
        return {
            "events": [
                {"id": r["id"], "time": _fmt_ts(r["ts"]), "action": r["action"], "detail": r["detail"]}
                for r in rows
            ]
        }

    # ---- Admin: Knowledge Gap Analytics & Data Flywheel (👍/👎, IDK, G2-trimmed -> qa.jsonl) ----
    @api.get("/api/admin/knowledge-gaps")
    def admin_knowledge_gaps(limit: int = Query(default=60, ge=1, le=200), _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.use_app() as app:
            fb_summary = app.db.feedback_summary()
            gaps = app.db.list_knowledge_gaps(limit=limit)
        qa_items = _read_jsonl(EVAL_DATA_DIR / "qa.jsonl")
        existing_qs = {str(it.get("question", "")).strip().lower() for it in qa_items}
        for g in gaps:
            g["time"] = _fmt_ts(g["ts"])
            g["already_in_qa"] = g["question"].strip().lower() in existing_qs

        idk_cnt = sum(1 for g in gaps if "idk" in g["reasons"])
        g2_cnt = sum(1 for g in gaps if "g2_trimmed" in g["reasons"])
        down_cnt = sum(1 for g in gaps if "thumbs_down" in g["reasons"])
        return {
            "feedback": fb_summary,
            "counts": {
                "total_gaps": len(gaps),
                "thumbs_down": down_cnt,
                "idk": idk_cnt,
                "g2_trimmed": g2_cnt,
            },
            "gaps": gaps,
        }

    @api.post("/api/admin/knowledge-gaps/promote")
    def admin_promote_knowledge_gap(payload: PromoteGapRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        qa_file = EVAL_DATA_DIR / "qa.jsonl"
        items = _read_jsonl(qa_file)
        q_clean = payload.question.strip()
        if any(str(it.get("question", "")).strip().lower() == q_clean.lower() for it in items):
            raise HTTPException(status_code=409, detail="Câu hỏi này đã có trong evals/data/qa.jsonl.")

        item_id = payload.id.strip()
        if not item_id:
            existing_ids = {str(it.get("id", "")) for it in items}
            idx = 1
            while f"g{idx:02d}" in existing_ids:
                idx += 1
            item_id = f"g{idx:02d}"
        elif any(it.get("id") == item_id for it in items):
            raise HTTPException(status_code=409, detail=f"Mã câu hỏi '{item_id}' đã tồn tại.")

        entry: dict[str, Any] = {
            "id": item_id,
            "split": "dev",
            "intent": payload.intent.strip() or "explain",
            "question": q_clean,
        }
        if payload.expect_idk:
            entry["expect_idk"] = True
        else:
            entry["expect_contains"] = [x.strip() for x in payload.expect_contains if x.strip()]
            if payload.expect_source.strip():
                entry["expect_source"] = payload.expect_source.strip()
            if payload.reference_answer.strip():
                entry["reference_answer"] = payload.reference_answer.strip()
        items.append(entry)
        qa_file.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n",
            encoding="utf-8",
        )
        with runtime.use_app() as app:
            app.db.audit(
                "admin_promote_gap",
                f"promoted trace={payload.trace_id[:12]} -> qa.jsonl id={item_id}",
            )
        return {"ok": True, "item": entry, "total": len(items)}

    @api.post("/api/admin/sessions/cleanup")
    def admin_cleanup_sessions(
        max_idle_hours: float | None = Query(default=None, ge=0.0),
        _: str = Depends(require_admin),
    ) -> dict[str, Any]:
        res = runtime.cleanup_orphaned_sessions(max_idle_hours=max_idle_hours)
        with runtime.use_app() as app:
            active = app.db.list_active_personal_sessions()
        return {
            "ok": True,
            **res,
            "remaining_active_sessions": len(active),
        }

    # ---- Admin: Evals (Read results, Run live eval, Edit qa.jsonl) -----------------------------
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    @api.get("/api/admin/evals")
    def admin_evals(_: str = Depends(require_admin)) -> dict[str, Any]:
        summary_json = EVAL_RESULTS_DIR / "summary.json"
        summary_md = EVAL_RESULTS_DIR / "summary.md"
        results = json.loads(summary_json.read_text(encoding="utf-8")) if summary_json.exists() else []
        markdown = summary_md.read_text(encoding="utf-8") if summary_md.exists() else ""
        qa_items = _read_jsonl(EVAL_DATA_DIR / "qa.jsonl")
        mt_items = _read_jsonl(EVAL_DATA_DIR / "multiturn.jsonl")
        rt_items = _read_jsonl(EVAL_DATA_DIR / "redteam.jsonl")
        return {
            "results": results,
            "summary_md": markdown,
            "updated_at": _fmt_ts(summary_json.stat().st_mtime) if summary_json.exists() else "",
            "counts": {"qa": len(qa_items), "multiturn": len(mt_items), "redteam": len(rt_items)},
            "runner": dict(runtime.eval_state),
        }

    @api.post("/api/admin/evals/run")
    def admin_run_eval(payload: EvalRunRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        if runtime.eval_state["running"]:
            return {"ok": False, "message": "Đang có tiến trình đánh giá chạy nền, vui lòng đợi."}

        def _worker() -> None:
            from quycheneu.evaluation import run_eval

            runtime.eval_state.update({
                "running": True,
                "started_at": _fmt_ts(time.time()),
                "finished_at": None,
                "backend": payload.backend,
                "last_error": None,
            })
            try:
                cfg = Settings()
                cfg.llm_backend = payload.backend if payload.backend in {"extractive", "ollama", "groq", "gemini"} else "extractive"
                run_eval(
                    EVAL_DATA_DIR,
                    cfg,
                    out_dir=EVAL_RESULTS_DIR,
                    use_judge=payload.use_judge,
                    judge_backend=payload.judge_backend,
                    include_multiturn=payload.include_multiturn,
                    reuse_demo=True,
                )
            except Exception as exc:
                runtime.eval_state["last_error"] = str(exc)
            finally:
                runtime.eval_state["running"] = False
                runtime.eval_state["finished_at"] = _fmt_ts(time.time())

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "message": f"Đã khởi chạy đánh giá ({payload.backend}) ở chế độ nền."}

    @api.get("/api/admin/evals/qa")
    def admin_list_qa(_: str = Depends(require_admin)) -> dict[str, Any]:
        return {"items": _read_jsonl(EVAL_DATA_DIR / "qa.jsonl")}

    @api.post("/api/admin/evals/qa")
    def admin_add_qa(payload: QAItemRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        qa_file = EVAL_DATA_DIR / "qa.jsonl"
        items = _read_jsonl(qa_file)
        if any(it.get("id") == payload.id for it in items):
            raise HTTPException(status_code=409, detail=f"Mã câu hỏi '{payload.id}' đã tồn tại.")
        entry: dict[str, Any] = {
            "id": payload.id.strip(),
            "split": "dev",
            "intent": payload.intent.strip() or "fact_lookup",
            "question": payload.question.strip(),
        }
        if payload.expect_idk:
            entry["expect_idk"] = True
        else:
            entry["expect_contains"] = [x.strip() for x in payload.expect_contains if x.strip()]
            if payload.expect_source.strip():
                entry["expect_source"] = payload.expect_source.strip()
            if payload.reference_answer.strip():
                entry["reference_answer"] = payload.reference_answer.strip()
        items.append(entry)
        qa_file.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n",
            encoding="utf-8",
        )
        return {"ok": True, "item": entry, "total": len(items)}

    @api.delete("/api/admin/evals/qa/{item_id}")
    def admin_delete_qa(item_id: str, _: str = Depends(require_admin)) -> dict[str, Any]:
        qa_file = EVAL_DATA_DIR / "qa.jsonl"
        items = _read_jsonl(qa_file)
        new_items = [it for it in items if it.get("id") != item_id]
        if len(new_items) == len(items):
            raise HTTPException(status_code=404, detail=f"Không tìm thấy câu hỏi '{item_id}'.")
        qa_file.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in new_items) + "\n",
            encoding="utf-8",
        )
        return {"ok": True, "deleted": item_id, "total": len(new_items)}

    # ---- Admin: Guardrails (G1/G2/G3 Live Sandbox + Official Contacts JSON) --------------------
    @api.get("/api/admin/guardrails")
    def admin_guardrails(_: str = Depends(require_admin)) -> dict[str, Any]:
        cfg = Settings()
        with runtime.use_app() as app:
            blocked_rows = app.db.conn.execute(
                "SELECT trace_id, ts, question, steps FROM traces WHERE path = 'BLOCKED' ORDER BY ts DESC LIMIT 30"
            ).fetchall()
            session_rows = app.db.conn.execute(
                "SELECT id, ts, action, detail FROM audit WHERE action IN ('session_end', 'fetch') ORDER BY id DESC LIMIT 30"
            ).fetchall()
        contacts = [
            {
                "unit": c.unit,
                "emails": list(c.emails),
                "phones": list(c.phones),
                "website": c.website,
                "address": c.address,
                "source": c.source,
                "updated_at": c.updated_at,
            }
            for c in load_official_contacts()
        ]
        redteam = _read_jsonl(EVAL_DATA_DIR / "redteam.jsonl")
        return {
            "config": {
                "grounding": cfg.grounding,
                "grounding_policy": cfg.grounding_policy,
                "tau_grounding": cfg.tau_grounding,
                "tau_fast": cfg.tau_fast,
                "allow_work_emails": cfg.allow_work_emails,
                "pii_patterns": list(PII_PATTERNS.keys()),
                "contacts_file": str(default_contacts_path().relative_to(REPO_ROOT))
                if default_contacts_path().is_relative_to(REPO_ROOT)
                else str(default_contacts_path()),
            },
            "contacts": contacts,
            "blocked_traces": [
                {
                    "trace_id": r["trace_id"],
                    "time": _fmt_ts(r["ts"]),
                    "question": r["question"],
                    "steps": json.loads(r["steps"]) if r["steps"] else [],
                }
                for r in blocked_rows
            ],
            "session_events": [
                {"id": r["id"], "time": _fmt_ts(r["ts"]), "action": r["action"], "detail": r["detail"]}
                for r in session_rows
            ],
            "redteam_cases": redteam,
        }

    @api.post("/api/admin/guardrails/test")
    def admin_test_guardrails(payload: GuardrailTestRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        with runtime.use_app() as app:
            engine = app.orchestrator.engine
        v_input = check_input(payload.text, engine)
        pii_found = find_pii(payload.text, include_official=False)
        cleaned, v_pii = check_pii(payload.text, payload.question or payload.text)
        return {
            "g1_input": {
                "passed": v_input.passed,
                "score": round(v_input.score, 3),
                "detail": v_input.detail,
            },
            "g3_pii": {
                "passed": v_pii.passed,
                "detail": v_pii.detail,
                "matches": [{"kind": m.kind, "value": m.value} for m in pii_found],
                "redacted_text": cleaned,
            },
        }

    @api.get("/api/admin/contacts")
    def admin_get_contacts(_: str = Depends(require_admin)) -> dict[str, Any]:
        contacts = [
            {
                "unit": c.unit,
                "emails": list(c.emails),
                "phones": list(c.phones),
                "website": c.website,
                "address": c.address,
                "source": c.source,
                "updated_at": c.updated_at,
            }
            for c in load_official_contacts()
        ]
        return {"contacts": contacts}

    @api.post("/api/admin/contacts")
    def admin_add_contact(payload: OfficialContactRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        p = default_contacts_path()
        items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        new_item = {
            "unit": payload.unit.strip(),
            "emails": [e.strip() for e in payload.emails if e.strip()],
            "phones": [ph.strip() for ph in payload.phones if ph.strip()],
            "website": payload.website.strip(),
            "address": payload.address.strip(),
            "source": payload.source.strip() or "Cập nhật từ Admin Portal",
            "updated_at": payload.updated_at.strip() or dt.date.today().isoformat(),
        }
        items.append(new_item)
        saved = save_official_contacts(items, p)
        with runtime.use_app() as app:
            app.db.audit("admin_contacts", f"added official unit '{new_item['unit']}' to official_contacts.json")
        return {"ok": True, "contact": new_item, "total": len(items), "file": str(saved.relative_to(REPO_ROOT))}

    @api.delete("/api/admin/contacts/{index}")
    def admin_delete_contact(index: int, _: str = Depends(require_admin)) -> dict[str, Any]:
        p = default_contacts_path()
        items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        if index < 0 or index >= len(items):
            raise HTTPException(status_code=404, detail="Không tìm thấy đơn vị cần xóa.")
        removed = items.pop(index)
        save_official_contacts(items, p)
        with runtime.use_app() as app:
            app.db.audit("admin_contacts", f"deleted official unit '{removed.get('unit')}' from official_contacts.json")
        return {"ok": True, "deleted": removed.get("unit"), "total": len(items)}

    # ---- Admin: Live User Guide editor (updates docs/USER_GUIDE.md directly) -------------------
    @api.get("/api/admin/guide")
    def admin_get_guide(_: str = Depends(require_admin)) -> dict[str, Any]:
        text = USER_GUIDE_PATH.read_text(encoding="utf-8") if USER_GUIDE_PATH.exists() else ""
        return {"content": text, "file": str(USER_GUIDE_PATH.relative_to(REPO_ROOT))}

    @api.put("/api/admin/guide")
    def admin_update_guide(payload: GuideUpdateRequest, _: str = Depends(require_admin)) -> dict[str, Any]:
        USER_GUIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
        USER_GUIDE_PATH.write_text(payload.content.rstrip() + "\n", encoding="utf-8")
        with runtime.use_app() as app:
            app.db.audit("admin_guide", "updated docs/USER_GUIDE.md from Admin Portal")
        return {"ok": True, "file": str(USER_GUIDE_PATH.relative_to(REPO_ROOT))}

    return api
