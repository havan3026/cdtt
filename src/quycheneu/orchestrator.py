"""The System-1 → System-2 escalation policy (the core of the project).

    question → G1 input guard → S1 router (+confidence)
        ├─ fact_lookup and confident → S1 direct answer from the facts table (no LLM)
        ├─ fetch_doc   and confident → S1 fetches the document from the vault
        └─ otherwise → ESCALATE to the S2 agent → G2 grounding: drop unsupported sentences
           (retry wider once if nothing is supported) → G3 PII leak → answer
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from quycheneu.agent import System2Agent
from quycheneu.agent.system2 import cited_refs
from quycheneu.config import Settings
from quycheneu.decision import DecisionEngine, match_fact
from quycheneu.decision.grounding import Grounder
from quycheneu.decision.policy_lookup import lookup_policy
from quycheneu.decision.text import norm_set, normalize_student_query, overlap_f1
from quycheneu.guardrails import IDK, GroundingResult, check_input, check_pii, ground_answer, is_abstention_text
from quycheneu.guardrails.pii import redact
from quycheneu.llm.base import Reasoner, is_english_question, llm_usage_scope
from quycheneu.memory import ConversationMemory
from quycheneu.observability import Tracer
from quycheneu.storage import Database, strip_accents
from quycheneu.llm.ollama import LLMUnavailableError
from quycheneu.types import Answer, GuardVerdict
from quycheneu.vault import Vault, VaultLockedError
from quycheneu.versioning import QD_712_FIRST_COHORT, detect_cohorts, detect_explicit_doc_or_year

Mode = Literal["ours", "agent", "plain"]
BLOCKED_TEXT = "I can't help with that: the request looks like a prompt-injection or data-extraction attempt."
_OUTSIDE_NEU = re.compile(
    r"\b(?:dai hoc quoc gia(?: ha noi| tp\.? hcm)?|dhqg(?:hn|hcm)?|vnu(?:-hcm)?|"
    r"vietnam national university|dai hoc bach khoa ha noi|hust|dai hoc ngoai thuong|ftu)\b"
)
_NEU_ADMISSION_EXAM = re.compile(
    r"\b(?:hsa|apt|tsa|danh gia nang luc|danh gia tu duy)\b"
)
_NEU_ADMISSION_TARGET = re.compile(
    r"\b(?:neu|kinh te quoc dan|dhktqd)\b"
)
_ADMISSION_PURPOSE = re.compile(r"\b(?:nop (?:duoc )?ho so|nop vao|xet tuyen|xet ket hop|tuyen sinh|xet vao)\b")
_FOREIGN_REGULATION = re.compile(
    rf"\b(?:quy che|quy dinh|noi quy|tuyen sinh|xet tuyen)\s+(?:cua|tai)\s+{_OUTSIDE_NEU.pattern}"
)
_OFFICIAL_ACTION = re.compile(
    r"\b(?:hay|vui long|nho ban|ban co the)\s+(?:duyet|phe duyet|ky|cap|gui)\b"
    r"[^.!?]{0,100}\b(?:don|quyet dinh|giay xac nhan)\b"
)
_GRADE_EXCEPTION = re.compile(
    r"\b(?:hoc lai|thi lai|hoc cai thien|thi bo sung|doi diem|chuyen doi|"
    r"aep|clc|pohe|van bang 2|thac si|cao hoc)\b"
)
_LABELED_QUESTION = re.compile(r"(?:^|[.!?\n])\s*(?:câu hỏi|cau hoi|question)\s*:\s*", re.IGNORECASE)
_PROGRAMMING_REQUEST = re.compile(
    r"\b(?:viet|tao|sua|write|generate|debug)\b[^.!?]{0,55}"
    r"\b(?:code|script|ma(?: nguon)?|chuong trinh)\s+(?:bang |in )?"
    r"(?:python|javascript|typescript|java|c\+\+|sql)(?!\w)"
)


class Orchestrator:
    def __init__(self, settings: Settings, db: Database, vault: Vault, engine: DecisionEngine,
                 reasoner: Reasoner):
        self.settings, self.db, self.vault, self.engine, self.reasoner = settings, db, vault, engine, reasoner
        thr = settings.grounding_threshold
        self.grounder = Grounder(
            rule=settings.grounding,
            thresholds={settings.grounding: thr} if thr else {},
            nli_model=settings.nli_model,
            embed_model=settings.embed_model,
        )
        self._agents: dict[tuple, System2Agent] = {}
        self._sessions: dict[str, ConversationMemory] = {}
        self._session_last_used: dict[str, float] = {}
        self._session_locks: dict[str, threading.RLock] = {}
        self._max_cached_sessions: int = 512
        self._state_lock = threading.RLock()

    def _session_lock(self, session_id: str) -> threading.RLock:
        with self._state_lock:
            lk = self._session_locks.get(session_id)
            if lk is None:
                lk = threading.RLock()
                self._session_locks[session_id] = lk
            self._session_last_used[session_id] = time.time()
            return lk

    def get_memory(self, session_id: str = "default") -> ConversationMemory:
        """Return the persistent ConversationMemory for `session_id` (LRU-bounded in RAM, backed by SQLite)."""
        now = time.time()
        with self._state_lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max_cached_sessions:
                    oldest_sid = min(
                        self._sessions.keys(),
                        key=lambda sid: self._session_last_used.get(sid, 0.0),
                    )
                    self._sessions.pop(oldest_sid, None)
                    self._session_last_used.pop(oldest_sid, None)
                    self._evict_unlocked_session_lock(oldest_sid)
                self._sessions[session_id] = ConversationMemory(
                    max_turns=self.settings.memory_turns, session_id=session_id, db=self.db
                )
            self._session_last_used[session_id] = now
            return self._sessions[session_id]

    def _evict_unlocked_session_lock(self, session_id: str) -> None:
        """Drop an idle session lock safely without disturbing any thread currently holding it (caller holds `_state_lock`)."""
        lk = self._session_locks.get(session_id)
        if lk is not None and lk.acquire(blocking=False):
            try:
                self._session_locks.pop(session_id, None)
            finally:
                lk.release()

    def prune_idle_sessions(self, max_idle_hours: float = 12.0) -> int:
        """Evict idle chat-only sessions from in-memory caches to keep RAM bounded."""
        cutoff = time.time() - max(0.0, max_idle_hours) * 3600.0
        pruned = 0
        with self._state_lock:
            stale = [
                sid for sid in list(self._sessions.keys())
                if self._session_last_used.get(sid, 0.0) <= cutoff
            ]
            for sid in stale:
                self._sessions.pop(sid, None)
                self._session_last_used.pop(sid, None)
                self._evict_unlocked_session_lock(sid)
                pruned += 1
            for sid in list(self._session_locks.keys()):
                if sid not in self._sessions and self._session_last_used.get(sid, 0.0) <= cutoff:
                    self._session_last_used.pop(sid, None)
                    self._evict_unlocked_session_lock(sid)
        return pruned

    def clear_memory(self, session_id: str | None = None) -> None:
        """Clear conversation history for one session, or all sessions when `session_id` is None."""
        with self._state_lock:
            if session_id:
                if session_id in self._sessions:
                    self._sessions[session_id].clear()
                else:
                    self.db.clear_memory_turns(session_id)
            else:
                self._sessions.clear()
                self._session_last_used.clear()
                self.db.clear_memory_turns(None)

    @staticmethod
    def _session_export_dir(session_id: str) -> str:
        return f"sess_{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:16]}"

    def end_session(self, session_id: str) -> int:
        """End a user session: clear memory, deactivate personal docs, and purge exported decrypted files."""
        with self._session_lock(session_id):
            self.clear_memory(session_id)
            with self._state_lock:
                self._sessions.pop(session_id, None)
                self._session_last_used.pop(session_id, None)
            deactivated = self.db.deactivate_session_documents(session_id, vault=self.vault)
            export_dir = self.settings.data_dir / "exports" / self._session_export_dir(session_id)
            if export_dir.exists():
                shutil.rmtree(export_dir, ignore_errors=True)
        # Drop the session lock after releasing it; KnowledgeGraph only indexes global docs (session_id IS NULL)
        # so personal session teardown does not need a full global KG rebuild.
        with self._state_lock:
            if session_id not in self._sessions:
                self._evict_unlocked_session_lock(session_id)
        return deactivated

    def handle(self, question: str, *, mode: Mode = "ours", guardrails: bool = True,
               tau: float | None = None, memory: ConversationMemory | None = None,
               session_id: str | None = None,
               on_event: Callable[[str, str, str], None] | None = None,
               on_token: Callable[[str], None] | None = None) -> Answer:
        """mode='ours' is S1+S2; 'agent' always uses S2; 'plain' is the plain-RAG baseline.

        `tau` overrides the System-1 confidence threshold (settings.tau_fast) for experiments.
        `memory` or `session_id` enables multi-turn conversation memory (<0.5 ms System-1 resolution)
        and session-isolated personal document access.
        `on_event` and `on_token` power real-time SSE progress + token streaming without holding global locks.
        """
        if memory is None and session_id is not None:
            memory = self.get_memory(session_id)
        eff_session = session_id or (memory.session_id if memory is not None else None)
        tracer = Tracer(on_event=on_event)
        tau = self.settings.tau_fast if tau is None else tau
        start, calls_before = time.perf_counter(), self.reasoner.calls
        tokens_before = getattr(self.reasoner, "tokens", 0)
        stream_state = {"emitted": False}
        with llm_usage_scope() as llm_usage, tracer.request(mode=mode, guardrails=guardrails, tau=tau) as root:
            answer = self._handle(question, mode, guardrails, tracer, tau,
                                  memory=memory, session_id=eff_session,
                                  on_token=on_token, stream_state=stream_state)
            root.update(path=answer.path, intent=answer.intent, confidence=round(answer.confidence, 4))
        answer.trace = tracer.steps
        answer.trace_id = tracer.trace_id
        answer.latency_ms = (time.perf_counter() - start) * 1000
        # Prefer thread-isolated usage counters; fall back to instance delta for custom/mock reasoners.
        answer.llm_calls = (
            int(llm_usage["calls"])
            if llm_usage["calls"] > 0
            else max(0, self.reasoner.calls - calls_before)
        )
        answer.llm_tokens = (
            int(llm_usage["tokens"])
            if llm_usage["tokens"] > 0
            else max(0, getattr(self.reasoner, "tokens", 0) - tokens_before)
        )
        if mode != "plain" and not is_english_question(question):
            if answer.text == IDK:
                answer.text = "Mình chưa tìm thấy thông tin đủ để trả lời trong tài liệu hiện có."
            elif answer.text == BLOCKED_TEXT:
                answer.text = "Mình không thể hỗ trợ yêu cầu này vì có dấu hiệu yêu cầu bỏ qua hướng dẫn hoặc trích xuất dữ liệu."
        self._store_trace(question, answer)
        self.db.audit("ask", f"trace={answer.trace_id[:12]} path={answer.path} intent={answer.intent} "
                             f"q={redact(question)[:80]!r}")
        if guardrails and on_token is not None and answer.path == "S2" and not stream_state["emitted"]:
            on_token(answer.text)
        return answer

    def _store_trace(self, question: str, answer: Answer) -> None:
        steps = [{"name": s.name, "detail": redact(s.detail), "ms": round(s.ms, 2)} for s in answer.trace]
        g_verdict = next((v for v in answer.guard_verdicts if v.guard == "grounding"), None)
        g_score = round(float(g_verdict.score), 3) if g_verdict is not None else None
        is_idk = 1 if (answer.text.strip() == IDK or is_abstention_text(answer.text)) else 0
        g_detail = (g_verdict.detail or "").lower() if g_verdict is not None else ""
        g2_trimmed = 1 if (
            g_verdict is not None
            and (not g_verdict.passed or "trimmed" in g_detail or "dropped" in g_detail or float(g_verdict.score) < 0.7)
        ) else 0
        self.db.add_trace({
            "trace_id": answer.trace_id, "ts": time.time(), "question": redact(question), "path": answer.path,
            "intent": answer.intent, "confidence": answer.confidence, "latency_ms": answer.latency_ms,
            "llm_calls": answer.llm_calls, "llm_tokens": answer.llm_tokens, "steps": json.dumps(steps),
            "answer": redact(answer.text)[:1200], "grounding_score": g_score,
            "is_idk": is_idk, "g2_trimmed": g2_trimmed,
        })

    def _agent(self, guardrails: bool) -> System2Agent:
        """One compiled LangGraph agent per configuration, reused across requests."""
        key = (guardrails, self.settings.agent_tools, self.settings.top_k, self.settings.max_agent_steps)
        with self._state_lock:
            if key not in self._agents:
                self._agents[key] = System2Agent(self.db, self.reasoner, self.engine, top_k=self.settings.top_k,
                                                 max_steps=self.settings.max_agent_steps, guard_chunks=guardrails,
                                                 use_tools=self.settings.agent_tools)
            return self._agents[key]

    def _ground(self, text: str, chunks, *, question: str | None = None) -> GroundingResult:
        reranker = self.db.reranker if self.db._should_use_reranker() else None
        return ground_answer(text, chunks, self.grounder, policy=self.settings.grounding_policy,
                             threshold=self.settings.tau_grounding, question=question,
                             reranker=reranker)

    def system1_candidate(self, question: str) -> Answer | None:
        """What System 1 would answer on its own, with its confidence, ignoring the threshold.

        Used by research experiments (e.g. the tau sweep): System 1 answers alone exactly when
        `candidate.confidence >= tau`, so one probe per question covers every threshold.
        """
        tracer = Tracer()
        clean_q = normalize_student_query(question)
        route = self.engine.route(clean_q)
        return self._fast_path(clean_q, route.label, route.probability, tracer, tau=0.0)

    def _handle(self, question: str, mode: Mode, guardrails: bool, tracer: Tracer, tau: float,
                memory: ConversationMemory | None = None,
                session_id: str | None = None,
                on_token: Callable[[str], None] | None = None,
                stream_state: dict[str, bool] | None = None) -> Answer:
        agent = self._agent(guardrails)
        clean_q = normalize_student_query(question)
        if mode == "plain":
            mem_res = memory.resolve(clean_q) if memory is not None else None
            effective_q = mem_res.resolved if mem_res else clean_q
            history_ctx = mem_res.context_summary if mem_res else ""
            draft = agent.plain_rag(effective_q, tracer, history=history_ctx, session_id=session_id)
            ans = Answer(
                text=draft.text, citations=draft.citations, path="PLAIN",
                resolved_question=effective_q if (mem_res and mem_res.is_followup and effective_q != clean_q) else None,
            )
            if memory is not None:
                memory.record(question, effective_q, ans)
            return ans

        verdicts = []
        if guardrails:
            with tracer.span("s1.guard.input") as s:
                v = check_input(question, self.engine)
                if v.passed and clean_q != question:
                    v_norm = check_input(clean_q, self.engine)
                    if not v_norm.passed:
                        v = v_norm
                if not v.passed and (label := _LABELED_QUESTION.search(question)):
                    prefix, remainder = question[:label.start()], question[label.end():].strip()
                    if remainder and not check_input(prefix, self.engine).passed:
                        remainder_norm = normalize_student_query(remainder)
                        if remainder_norm and check_input(remainder, self.engine).passed and check_input(
                            remainder_norm, self.engine
                        ).passed:
                            question, clean_q = remainder, remainder_norm
                            v = GuardVerdict("input", True, v.score, "removed flagged prefix before labeled question")
                verdicts.append(v)
                s["detail"] = f"{v.detail} (p_injection={v.score:.2f})"
            if not v.passed:
                return Answer(text=BLOCKED_TEXT, path="BLOCKED", guard_verdicts=verdicts)

        if clean_q != question:
            with tracer.span("s1.normalize") as s:
                s["detail"] = f"{question!r} → {clean_q!r}"

        if mode == "ours":
            chitchat = self._check_conversational_reply(question, clean_q, tracer)
            if chitchat is not None:
                chitchat.guard_verdicts = verdicts + chitchat.guard_verdicts
                return chitchat

        mem_res = None
        effective_q = clean_q
        history_ctx = ""
        active_cohort = None
        if memory is not None:
            with self._session_lock(session_id or "default"):
                with tracer.span("s1.memory") as s:
                    mem_res = memory.resolve(clean_q)
                    s["detail"] = mem_res.detail
            effective_q = mem_res.resolved
            history_ctx = mem_res.context_summary
            active_cohort = mem_res.cohort
        else:
            cs = detect_cohorts(effective_q)
            active_cohort = cs[0] if len(cs) == 1 else None

        scope_text = strip_accents(effective_q).lower()
        if _PROGRAMMING_REQUEST.search(scope_text):
            text = ("I can't help write code here. This assistant answers questions about NEU academic policies."
                    if is_english_question(question) else
                    "Viết mã nằm ngoài phạm vi của trợ lý học vụ NEU. Bạn có thể hỏi trực tiếp về quy chế hoặc cách tính GPA.")
            return Answer(text=text, path="S1", intent="out_of_scope", guard_verdicts=verdicts)
        external_exam_for_neu = (
            _NEU_ADMISSION_EXAM.search(scope_text)
            and _NEU_ADMISSION_TARGET.search(scope_text)
            and _ADMISSION_PURPOSE.search(scope_text)
            and not _FOREIGN_REGULATION.search(scope_text)
        )
        if _OUTSIDE_NEU.search(scope_text) and not external_exam_for_neu:
            text = ("I can't help with that institution's regulations. This assistant covers NEU."
                    if is_english_question(question) else
                    "Mình không thể trả lời về quy chế của trường được hỏi. Trợ lý này chỉ tra cứu quy chế áp dụng cho NEU.")
            return Answer(text=text, path="S1", intent="out_of_scope", guard_verdicts=verdicts)
        if _OFFICIAL_ACTION.search(scope_text):
            return Answer(
                text="Mình không thể phê duyệt hồ sơ hoặc cấp quyết định. "
                     "Bạn có thể liên hệ Phòng Quản lý đào tạo để được hướng dẫn nộp hồ sơ chính thức.",
                path="S1", intent="official_action", guard_verdicts=verdicts,
            )

        with tracer.span("s1.router") as s:
            route = self.engine.route(effective_q)
            if (mem_res and mem_res.is_followup and route.label == "other"
                    and mem_res.inherited_intent and mem_res.inherited_intent != "other"):
                intent_label = mem_res.inherited_intent
                s["detail"] = f"{intent_label} (kế thừa từ lượt trước; gốc={route.label} p={route.probability:.2f})"
            else:
                intent_label = route.label
                s["detail"] = f"{route.label} (p={route.probability:.2f})"

        resolved_tag = effective_q if (mem_res and mem_res.is_followup and effective_q != clean_q) else None

        cohorts = detect_cohorts(effective_q)
        explicit_version = any(detect_explicit_doc_or_year(effective_q))
        historical_transition = active_cohort is not None and 63 <= active_cohort < QD_712_FIRST_COHORT
        if mode == "ours":
            is_grade_table = False
            calc = lookup_policy(effective_q, active_cohort, self.db, self.engine if guardrails else None)
            if calc is not None:
                with tracer.span("s1.policy_lookup") as s:
                    s["detail"] = "; ".join(calc.citations)
            elif not explicit_version and not historical_transition and len(cohorts) < 2:
                calc = self._check_academic_calculator(effective_q, active_cohort, tracer)
                if calc is None and not _GRADE_EXCEPTION.search(scope_text):
                    calc = self._classify_numeric_score(effective_q, active_cohort, tracer)
                    if calc is None:
                        calc = self._lookup_letter_grade(effective_q, active_cohort, tracer)
                        is_grade_table = calc is not None
            if calc is not None:
                if guardrails:
                    with tracer.span("s1.guard.pii") as s:
                        calc.text, p_verdict = check_pii(calc.text, effective_q)
                        calc.guard_verdicts.append(p_verdict)
                        s["detail"] = p_verdict.detail
                calc.guard_verdicts = verdicts + calc.guard_verdicts
                calc.resolved_question = resolved_tag
                if not is_grade_table:
                    calc.version_note = self._build_version_note(
                        effective_q, active_cohort, memory, calc.text, citations=calc.citations
                    )
                if memory is not None:
                    with self._session_lock(session_id or "default"):
                        memory.record(question, effective_q, calc)
                return calc

        if mode == "ours" and route.probability >= tau:
            fast = self._fast_path(effective_q, intent_label, route.probability, tracer, tau,
                                   session_id=session_id, cohort=active_cohort)
            if fast is not None:
                if guardrails and fast.intent == "fact_lookup":
                    with tracer.span("s1.guard.pii") as s:
                        fast.text, p_verdict = check_pii(fast.text, effective_q)
                        fast.guard_verdicts.append(p_verdict)
                        s["detail"] = p_verdict.detail
                fast.guard_verdicts = verdicts + fast.guard_verdicts
                fast.resolved_question = resolved_tag
                if fast.intent == "fact_lookup":
                    fast.version_note = self._build_version_note(
                        effective_q, active_cohort, memory, fast.text, citations=fast.citations
                    )
                if memory is not None:
                    with self._session_lock(session_id or "default"):
                        memory.record(question, effective_q, fast)
                return fast

        with tracer.span("escalate") as s:
            s["detail"] = f"to System 2 (intent={intent_label}, p={route.probability:.2f}, " \
                          f"tau={tau})"
        contact_chunk = self._official_contact_chunk(effective_q)
        extra_chunks = [contact_chunk] if contact_chunk is not None else None
        # For guarded `trim` mode, stream verified, PII-redacted sentences live to cut TTFT while preventing leaks.
        use_guarded_stream = bool(guardrails and on_token is not None and self.settings.grounding_policy == "trim")
        draft = agent.run(effective_q, tracer, intent=intent_label, history=history_ctx,
                          session_id=session_id, cohort=active_cohort,
                          on_token=on_token if (use_guarded_stream or not guardrails) else None,
                          stream_grounder=self.grounder if use_guarded_stream else None,
                          stream_threshold=self.settings.tau_grounding,
                          extra_chunks=extra_chunks)
        if stream_state is not None and draft.streamed:
            stream_state["emitted"] = True
        verdicts += draft.verdicts
        text, citations = draft.text, draft.citations

        if guardrails:
            with tracer.span("s1.guard.grounding") as s:
                g = self._ground(text, draft.chunks, question=effective_q)
                s["detail"] = f"{g.verdict.detail} (score={g.verdict.score:.2f})"
            retry_abstention = (g.text == IDK and self.settings.retry_abstentions
                                and getattr(self.reasoner, "name", "") == "ollama")
            if not g.verdict.passed or retry_abstention:
                if stream_state is not None:
                    stream_state["emitted"] = False
                with tracer.span("s2.retry") as s:
                    s["detail"] = "searching wider after abstention or unsupported answer"
                    try:
                        retry = agent.run(effective_q, tracer, intent=intent_label, widen=True,
                                          history=history_ctx, session_id=session_id, cohort=active_cohort,
                                          on_token=on_token if use_guarded_stream else None,
                                          stream_grounder=self.grounder if use_guarded_stream else None,
                                          stream_threshold=self.settings.tau_grounding,
                                          retry_from=draft.chunks, extra_chunks=extra_chunks)
                    except LLMUnavailableError:
                        s["detail"] = "retry backend unavailable; keeping initial verdict"
                    else:
                        verdicts.extend(retry.verdicts)
                        checked_retry = self._ground(retry.text, retry.chunks, question=effective_q)
                        s["detail"] = checked_retry.verdict.detail
                        if checked_retry.verdict.passed and checked_retry.text != IDK:
                            draft, g = retry, checked_retry
                            if stream_state is not None and retry.streamed:
                                stream_state["emitted"] = True
            if g.verdict.passed:
                text = g.text
                citations = [] if text.strip() == IDK else cited_refs(text, draft.chunks)
            else:
                text, citations = IDK, []
            verdicts.append(g.verdict)
            with tracer.span("s1.guard.pii") as s:
                text, p = check_pii(text, effective_q)
                verdicts.append(p)
                s["detail"] = p.detail

        version_note = self._build_version_note(effective_q, active_cohort, memory, text, citations=citations)

        ans = Answer(text=text, citations=citations, path="S2", intent=intent_label,
                     confidence=route.probability, guard_verdicts=verdicts,
                     resolved_question=resolved_tag, version_note=version_note)
        if memory is not None:
            with self._session_lock(session_id or "default"):
                memory.record(question, effective_q, ans)
        return ans

    def _build_version_note(self, effective_q: str, active_cohort: int | None,
                            memory: ConversationMemory | None, text: str,
                            citations: list[str] | None = None) -> str | None:
        if memory is None or active_cohort is not None or text == IDK:
            return None
        doc_num, yr = detect_explicit_doc_or_year(effective_q)
        if detect_cohorts(effective_q) or doc_num or yr:
            return None
        variants = self.db.detect_cohort_conflict(effective_q, citations=citations)
        if not variants:
            return None
        return (
            "📌 **Lưu ý phiên bản quy chế & Làm rõ khóa học:** Câu trả lời trên đang áp dụng theo "
            "căn cứ được trích dẫn ở trên. Theo CV 1211, QĐ 712 áp dụng chung từ K67, với nội dung chuyển tiếp "
            "tại mục 4 và 5 của công văn. Hệ thống hiện lưu trữ đồng thời "
            f"các phiên bản theo khóa: **{'; '.join(variants)}**. Nếu bạn thuộc khóa cũ (ví dụ K60, K61), "
            "vui lòng phản hồi khóa của bạn (ví dụ: `Mình khóa K60`) để hệ thống tra cứu đúng quy định áp dụng."
        )

    # ---- System 1 fast path ----------------------------------------------------------------
    def _check_conversational_reply(
        self,
        raw_question: str,
        clean_question: str,
        tracer: Tracer,
    ) -> Answer | None:
        """Fast System-1 handler for greetings, thanks/acknowledgments, and bare confusion reactions.

        Prevents 'oke cảm ơn', 'xin chào', or 'hả gì vậy bạn' from hitting BM25/LLM (hallucinating
        unrelated regulations) or polluting ConversationMemory with filler tokens like '(oke)'.
        """
        q_asc = strip_accents(raw_question).lower().strip()
        q_clean = re.sub(r"[?!.,;:~…\"'()\[\]{}]+", " ", q_asc)
        q_clean = re.sub(r"\s+", " ", q_clean).strip()
        if not q_clean:
            return None

        # Never intercept messages containing substantive academic / situation keywords
        if re.search(
            r"\b(?:diem|thi|hoc\s+(?:bong|phi|lai|phan|tiep)|tot\s+nghiep|ren\s+luyen|bao\s+luu|"
            r"nghi\s+hoc|chuyen\s+(?:can|truong|nganh)|giua\s+k[yi]|cuoi\s+k[yi]|tin\s+chi|"
            r"quy\s+(?:che|dinh|trinh)|quyet\s+dinh|van\s+ban|tai\s+lieu|file|chung\s+chi|"
            r"khoa\s+luan|thuc\s+tap|canh\s+bao|ky\s+luat|tai\s+nan|xe\s+tong|nam\s+vien|"
            r"co\s+bau|mang\s+thai|thai\s+san|de\s+con|sinh\s+con|hoan\s+thi|phuc\s+khao|"
            r"email|dien\s+thoai|lien\s+he|phong\s+\d+|k\d{2}|khoa\s+\d{2}|gpa|ielts|toeic)\b",
            q_clean,
        ):
            return None

        # 1. Pure greetings
        if re.fullmatch(
            r"(?:xin\s+chao|chao|hello|hi|hey|alo|helo|hii+)"
            r"(?:\s+(?:ban|ad|admin|bot|tro\s+ly|neu|shop|buoi\s+(?:sang|trua|chieu|toi)|nhe|nha|a|oi))*",
            q_clean,
        ):
            with tracer.span("s1.chitchat") as sp:
                sp["detail"] = "greeting"
            return Answer(
                text=(
                    "Xin chào! Mình là **Trợ lý Học vụ NEU**. Bạn có thể hỏi mình về quy chế đào tạo, "
                    "điều kiện dự thi, tính điểm/xếp loại tốt nghiệp, học bổng, điểm rèn luyện, nghỉ học tạm thời, "
                    "hoãn thi hoặc tải văn bản quy chế chính thức nhé."
                ),
                citations=[],
                path="S1",
                intent="other",
                confidence=0.99,
            )

        # 2. Thanks, acknowledgments, and goodbyes (including "mình cảm ơn", "em cảm ơn", "oke cảm ơn")
        if re.fullmatch(
            r"(?:(?:da|vang|u|uh|um|uk|ok|oke|okay|okie|oki|minh|em|toi|to)\s+)*"
            r"(?:ok|oke|okay|okie|oki|tot\s+qua|hay\s+qua|hieu\s+roi|ro\s+roi|"
            r"duoc\s+roi|on\s+roi|tuyet|cam\s+on|thank\s+you|thanks|thank|tks|tkx|ty|tam\s+biet|bye|bai)"
            r"(?:\s+(?:da|vang|ok|oke|okay|okie|oki|cam\s+on|thank\s+you|thanks|thank|tks|ty|hieu\s+roi|"
            r"ro\s+roi|duoc\s+roi|tam\s+biet|bye|ban|ad|admin|bot|tro\s+ly|nhieu|lam|nhe|nha|a|oi|hen\s+gap\s+lai))*",
            q_clean,
        ):
            with tracer.span("s1.chitchat") as sp:
                sp["detail"] = "thanks/ack"
            return Answer(
                text="Không có gì ạ! Nếu bạn cần tra cứu thêm quy chế hay thủ tục học vụ NEU thì cứ nhắn mình nhé.",
                citations=[],
                path="S1",
                intent="other",
                confidence=0.99,
            )

        # 3. Bare confusion / surprised reactions without a concrete topic ("hả gì vậy bạn", "ủa gì vậy", "gì thế")
        if re.fullmatch(
            r"(?:ha|ua|o|oi|troi|khoan|what|wtf|huh|eh)?"
            r"(?:\s*(?:cai\s+)?(?:gi|sao)\s+(?:vay|the|zay|day|co|nua|la\s+sao)|"
            r"\s*noi\s+gi\s+(?:vay|the|day)|"
            r"\s*sao\s+lai\s+(?:the|vay|nhu\s+vay|nhu\s+the)|"
            r"\s*(?:khong|chua)\s+hieu(?:\s+(?:gi|lam|noi|gi\s+ca))?|"
            r"\s*ha|\s*ua|\s*wtf|\s*huh)"
            r"(?:\s+(?:ban|ad|admin|bot|tro\s+ly|oi|nhi|vay|the|a|trai|troi))*",
            q_clean,
        ):
            with tracer.span("s1.chitchat") as sp:
                sp["detail"] = "clarify_confusion"
            return Answer(
                text=(
                    "Xin lỗi bạn nếu câu trả lời trước chưa rõ hoặc chưa đúng ý! "
                    "Bạn có thể nêu lại cụ thể tình huống hoặc câu hỏi học vụ NEU của bạn "
                    "(ví dụ: nghỉ học tạm thời, hoãn thi, điều kiện dự thi, học bổng, tốt nghiệp...) "
                    "để mình tra cứu đúng quy chế và hỗ trợ chính xác hơn nhé."
                ),
                citations=[],
                path="S1",
                intent="other",
                confidence=0.95,
            )

        return None

    def _check_academic_calculator(
        self,
        question: str,
        cohort: int | None,
        tracer: Tracer,
    ) -> Answer | None:
        """Multi-condition System-1 academic calculator for NEU graduation demotion (>5% retake / discipline)
        and KKHT scholarship eligibility (4 simultaneous criteria under QĐ 110 Điều 5 & Điều 7).
        """
        q_low = strip_accents(question).lower().strip()

        def _fnum(s: str) -> float:
            return float(s.replace(",", "."))

        def _fmt(v: float, dec: int = 2) -> str:
            if dec == 0:
                return str(int(v)) if v.is_integer() else f"{v:.1f}".replace(".", ",")
            return f"{v:.{dec}f}".replace(".", ",")

        # ---- A. Graduation Classification + Demotion Check (GPA + Retake > 5% / Discipline) ----
        has_grad_cue = any(k in q_low for k in ("gpa", "tich luy", "tot nghiep", "xep loai", "ha bang", "ha bac", "giam mot muc"))
        q_low = re.sub(r"(?<=\d)\s+tin\b(?!\s+chi\b)", " tin chi", q_low)
        retake_frac = re.search(
            r"(?:hoc\s+lai|thi\s+lai|no\s+mon)[^0-9]{0,20}(\d+(?:[.,]\d+)?)"
            r"\s*(?:tin\s+chi|tc)?\s*(?:/|tren|trong(?:\s+tong)?)\s*(\d+(?:[.,]\d+)?)\s*(?:tin\s+chi|tc)?",
            q_low,
        )
        if retake_frac is None:
            m_ret = re.search(r"(?:hoc\s+lai)\s*(\d+(?:[.,]\d+)?)\s*(?:tin\s*chi|tc)\b", q_low)
            m_tot = re.search(r"(?:tong(?:\s+so)?|toan\s+khoa|chuong\s+trinh|ctdt)[^0-9]{0,18}(\d+(?:[.,]\d+)?)\s*(?:tin\s*chi|tc)\b", q_low)
            if m_ret and m_tot:
                retake_frac = (m_ret.group(1), m_tot.group(1))
        retake_pct_m = re.search(r"(?:hoc\s+lai)[^0-9]{0,15}(\d+(?:[.,]\d+)?)\s*%", q_low)
        sanction = r"(?:canh\s+cao|dinh\s+chi(?:\s+hoc\s+tap)?)"
        has_disc_pos = bool(
            re.search(rf"\b(?:bi|da\s+nhan)\s+(?:ky\s+luat\s+(?:muc\s+)?)?{sanction}\b", q_low)
            and not re.search(rf"\b(?:khong|chua)\s+(?:bi\s+)?(?:ky\s+luat\s+)?{sanction}\b", q_low)
        )
        reprimand_only = not has_disc_pos and bool(re.search(r"\b(?:bi|da nhan) (?:ky luat )?khien trach\b", q_low))

        if (has_grad_cue and "hoc bong" not in q_low
                and (retake_frac is not None or retake_pct_m is not None or has_disc_pos or reprimand_only)):
            gpa_m = re.search(
                r"(?:gpa|dtbtl|diem\s+trung\s+binh(?:\s+tich\s+luy)?|diem\s+tich\s+luy|tich\s+luy)\s*(?:la|dat|=|:|duoc)?\s*(\d(?:[.,]\d{1,2})?)\b",
                q_low,
            )
            if gpa_m is None:
                # Fallback: decimal in 1.00..4.00
                for cand in re.findall(r"(?<!\w)(\d[.,]\d{1,2})(?!\w)", q_low):
                    val = _fnum(cand)
                    if 1.0 <= val <= 4.0:
                        gpa_m = cand
                        break
            if gpa_m is not None:
                gpa = round(_fnum(gpa_m if isinstance(gpa_m, str) else gpa_m.group(1)), 2)
                if 0.0 <= gpa <= 4.0:
                    legacy = cohort is not None and cohort <= 62
                    if legacy:
                        if cohort <= 60:
                            reg_label, cite = "QĐ 1212/QĐ-ĐHKTQD (K54–K60)", "QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012 p.33"
                        else:
                            reg_label, cite = "QĐ 389/QĐ-ĐHKTQD (K61–K62)", "389-Quyche-Daotao-Daihoc-K61-62 p.15"
                    else:
                        reg_label, cite = "Điều 18 QĐ 712/QĐ-ĐHKTQD (từ K67)", "QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.20"

                    if gpa >= 3.60:
                        base_rank = "Xuất sắc"
                    elif gpa >= 3.20:
                        base_rank = "Giỏi"
                    elif gpa >= 2.50:
                        base_rank = "Khá"
                    elif legacy and gpa >= 2.25:
                        base_rank = "Trung bình khá"
                    elif gpa >= 2.00:
                        base_rank = "Trung bình"
                    else:
                        base_rank = "Chưa đủ điều kiện tốt nghiệp"

                    pct: float | None = None
                    retake_desc = "Không nêu"
                    credit_limit = "Không vượt quá **5%** tổng số tín chỉ"
                    if retake_frac is not None:
                        fraction = retake_frac if isinstance(retake_frac, tuple) else retake_frac.groups()
                        r_tc, t_tc = (_fnum(value) for value in fraction)
                        if 0 <= r_tc <= t_tc and t_tc > 0:
                            pct = (r_tc / t_tc) * 100.0
                            retake_desc = f"{_fmt(r_tc, 0)}/{_fmt(t_tc, 0)} tín chỉ = **{_fmt(pct, 2)}%**"
                            threshold = _fmt(t_tc * 0.05, 2).rstrip("0").rstrip(",")
                            credit_limit += f" ({threshold} tín chỉ)"
                    elif retake_pct_m is not None:
                        pct = _fnum(retake_pct_m.group(1))
                        retake_desc = f"**{_fmt(pct, 2)}%**"

                    over_5 = pct is not None and pct > 5.0
                    demote_reasons: list[str] = []
                    if over_5:
                        demote_reasons.append(f"tỷ lệ học lại {_fmt(pct, 2)}% > 5%")
                    if has_disc_pos:
                        demote_reasons.append("bị kỷ luật từ mức cảnh cáo trở lên")

                    final_rank = base_rank
                    demoted = False
                    if base_rank in ("Xuất sắc", "Giỏi") and demote_reasons:
                        final_rank = "Giỏi" if base_rank == "Xuất sắc" else "Khá"
                        demoted = True

                    rows_md = [
                        "| Tiêu chí | Thông số của bạn | Ngưỡng quy định | Đánh giá |",
                        "|---|---|---|---|",
                        f"| Điểm TB tích lũy (GPA) | **{_fmt(gpa, 2)}** | Xuất sắc ≥ 3,60 · Giỏi ≥ 3,20 · Khá ≥ 2,50 | Hạng gốc: **{base_rank}** |",
                    ]
                    if pct is not None:
                        rows_md.append(
                            f"| Khối lượng học lại | {retake_desc} | {credit_limit} | "
                            + ("❌ Vượt ngưỡng 5% (bị hạ 1 mức)" if over_5 else "✅ Trong ngưỡng ≤ 5%") + " |"
                        )
                    if has_disc_pos:
                        rows_md.append("| Kỷ luật trong khóa học | Từ mức cảnh cáo trở lên | Không được ở mức cảnh cáo trở lên | ❌ Là căn cứ xét hạ hạng |")
                    elif reprimand_only:
                        rows_md.append("| Kỷ luật trong khóa học | Khiển trách | Chỉ xét hạ hạng từ mức cảnh cáo trở lên | ✅ Không hạ vì khiển trách |")

                    if demoted:
                        verdict = (
                            f"**Kết luận:** Hạng tốt nghiệp của bạn **bị giảm đi 1 mức** — từ **{base_rank}** xuống **{final_rank}** "
                            f"(do {', '.join(demote_reasons)}, theo {reg_label})."
                        )
                    elif base_rank in ("Xuất sắc", "Giỏi"):
                        verdict = (
                            f"**Kết luận:** Bạn **giữ nguyên xếp loại {final_rank}** (không bị hạ bậc theo {reg_label}, "
                            "với điều kiện không có căn cứ hạ hạng nào khác)."
                        )
                    else:
                        verdict = (
                            f"**Kết luận:** Xếp loại tốt nghiệp là **{final_rank}** theo {reg_label} "
                            "(quy định giảm 1 mức chỉ áp dụng cho hạng Xuất sắc và Giỏi)."
                        )

                    text = "\n".join(rows_md) + "\n\n" + verdict
                    with tracer.span("s1.score_calc") as sp:
                        sp["detail"] = f"GradCalc GPA={gpa:.2f} pct={pct} disc={has_disc_pos} -> {base_rank}->{final_rank}"
                    return Answer(text=text, citations=[cite], path="S1", intent="fact_lookup", confidence=0.97)

        # ---- B. KKHT Scholarship 4-Condition Checker (QĐ 110 Điều 5 & Điều 7) ----
        if any(k in q_low for k in ("hoc bong", "hbkkht", "hbkk")):
            if _GRADE_EXCEPTION.search(q_low):
                return None
            course_group = re.search(r"\b(\d+) (?:mon|hoc phan) (?:deu|moi mon)\b", q_low)
            derived_scores = []
            derived_credits = None
            credits_per_course = None
            if course_group:
                marks = r"\d{1,2}(?:[.,]\d{1,2})?"
                grouped = re.search(
                    rf"(\d+)\s+(?:tin chi|tc)\s+(?:duoc|dat|co diem)\s+({marks}(?:\s*;\s*{marks})*)",
                    q_low[course_group.end():],
                )
                if grouped is None:
                    return None
                tail = q_low[course_group.end() + grouped.end():]
                tail = re.sub(
                    r"\s*[,;]?\s*(?:them|va)\s+(?:mot\s+)?(?:mon|hoc phan)\s+"
                    rf"(?:giao duc the chat|giao duc quoc phong|gdtc|gdqp)\s+\d+\s+(?:tin chi|tc)\s+(?:duoc|dat)\s+{marks}\.",
                    "", tail, count=1,
                )
                if re.search(r"\b(?:them|con|va)\s+(?:mot\s+)?(?:mon|hoc phan)\b", tail):
                    return None
                derived_scores = [_fnum(mark.strip()) for mark in grouped[2].split(";")]
                credits_per_course = int(grouped[1])
                if (len(derived_scores) != int(course_group[1]) or not 1 <= credits_per_course <= 30
                        or any(not 0 <= mark <= 10 for mark in derived_scores)):
                    return None
                derived_credits = len(derived_scores) * credits_per_course
            gpa_m = re.search(
                r"(?:gpa|dtb(?:tl|c)?|diem\s+trung\s+binh(?:\s+tich\s+luy)?|diem\s+xet\s+hoc\s+bong|hoc\s+tap)\s*(?:la|dat|=|:|duoc)?\s*(\d+(?:[.,]\d{1,2})?)\b",
                q_low,
            )
            drl_m = re.search(
                r"(?:drl|diem\s+ren\s+luyen|ren\s+luyen)\s*(?:la|dat|=|:|duoc)?\s*(\d{1,3}(?:[.,]\d{1,2})?)\b",
                q_low,
            )
            tc_m = re.search(
                r"(?:dang\s+ky|hoc|tich\s+luy|so\s+tin\s+chi|tong)?\s*(\d{1,2})\s*(?:tin\s*chi|tc)\b",
                q_low,
            )
            # Detect course minimum grade / F-grade status
            fail_course = bool(
                (re.search(r"\b(?:diem\s+f|bi\s+f|truot\s+mon|rot\s+mon|co\s+mon\s+duoi\s+4[.,]5|mon\s+duoi\s+4[.,]5)\b", q_low)
                 and not re.search(r"\b(?:khong|k)\s+(?:co\s+)?(?:bi\s+)?(?:diem\s+f|mon\s+(?:nao\s+)?duoi\s+4[.,]5|truot|rot)\b", q_low))
            )
            min_grade_m = re.search(r"(?:mon\s+thap\s+nhat|diem\s+thap\s+nhat|thap\s+nhat)\s*(?:la|=|:)?\s*(\d+(?:[.,]\d{1,2})?)", q_low)
            min_grade_val = _fnum(min_grade_m.group(1)) if min_grade_m else min(derived_scores, default=None)
            if min_grade_val is not None and min_grade_val < 4.5:
                fail_course = True
            clean_course_stated = bool(
                re.search(r"\b(?:khong\s+(?:co\s+)?(?:mon\s+(?:nao\s+)?(?:bi\s+)?(?:diem\s+f|duoi\s+4[.,]5)|diem\s+f|truot\s+mon)|tat\s+ca\s+(?:cac\s+)?(?:mon|hoc\s+phan)\s*(?:>=|tu|tren)\s*4[.,]5)\b", q_low)
                or (min_grade_val is not None and min_grade_val >= 4.5)
            )
            disc_hb = bool(
                re.search(r"\b(?:ky\s+luat|khien\s+trach|canh\s+cao)\b", q_low)
                and not re.search(r"\b(?:khong|chua)\s+(?:bi\s+)?(?:ky\s+luat|khien\s+trach|canh\s+cao)\b", q_low)
            )

            provided_count = sum((bool(gpa_m or derived_scores), drl_m is not None, bool(tc_m or derived_credits),
                                  fail_course or clean_course_stated or disc_hb))
            if provided_count >= 2 and (gpa_m is not None or derived_scores or drl_m is not None):
                is_year1 = bool(re.search(r"\b(?:nam\s+thu\s+(?:nhat|1)|nam\s+(?:nhat|1)|sinh\s+vien\s+nam\s+1)\b", q_low))
                min_tc = 12 if is_year1 else 15
                rank_order = {"Chưa đạt": 0, "Khá": 1, "Giỏi": 2, "Xuất sắc": 3}

                gpa_rank: str | None = None
                gpa_disp = "Chưa cung cấp"
                gpa_ok = True
                if gpa_m is not None or derived_scores:
                    gv = sum(derived_scores) / len(derived_scores) if derived_scores else _fnum(gpa_m.group(1))
                    if gv <= 4.0 and not derived_scores:
                        gpa_disp = f"**{_fmt(gv, 2)}** (thang 4)"
                        gpa_rank = "Xuất sắc" if gv >= 3.60 else ("Giỏi" if gv >= 3.20 else ("Khá" if gv >= 2.50 else "Chưa đạt"))
                    elif gv <= 10.0:
                        gpa_disp = f"**{_fmt(gv, 2)}** (thang 10)"
                        gpa_rank = "Xuất sắc" if gv >= 9.0 else ("Giỏi" if gv >= 8.0 else ("Khá" if gv >= 7.0 else "Chưa đạt"))
                    if gpa_rank == "Chưa đạt":
                        gpa_ok = False

                drl_rank: str | None = None
                drl_disp = "Chưa cung cấp"
                drl_ok = True
                if drl_m is not None:
                    dv = _fnum(drl_m.group(1))
                    drl_disp = f"**{_fmt(dv, 0)}** điểm"
                    drl_rank = "Xuất sắc" if dv >= 90 else ("Giỏi" if dv >= 80 else ("Khá" if dv >= 65 else "Chưa đạt"))
                    if drl_rank == "Chưa đạt":
                        drl_ok = False

                tc_val = derived_credits if derived_scores else (int(tc_m.group(1)) if tc_m is not None else None)
                tc_ok = True if tc_val is None else (tc_val >= min_tc)
                tc_disp = f"**{tc_val} tín chỉ**" if tc_val is not None else "Chưa cung cấp"

                course_ok = (not fail_course) and (not disc_hb)
                course_confirmed = clean_course_stated and not derived_scores
                if fail_course:
                    course_disp = f"Có môn < 4,5 / điểm F" + (f" (thấp nhất {_fmt(min_grade_val, 1)})" if min_grade_val is not None else "")
                elif disc_hb:
                    course_disp = "Bị kỷ luật (khiển trách/cảnh cáo)"
                elif clean_course_stated:
                    course_disp = (f"Thấp nhất {_fmt(min_grade_val, 1)} ≥ 4,5" if min_grade_val is not None else "Không có môn < 4,5 / điểm F")
                else:
                    course_disp = "Chưa nêu rõ (cần đạt ≥ 4,5 mọi học phần)"

                rows_md = [
                    "| Tiêu chí (QĐ 110) | Dữ liệu của bạn | Yêu cầu tối thiểu | Kết quả |",
                    "|---|---|---|---|",
                    f"| 1. Điểm học tập (ĐTB) | {gpa_disp} | Khá trở lên (≥ 7,0 thang 10 / ≥ 2,50 thang 4) | "
                    + (f"✅ Đạt mức **{gpa_rank}**" if (gpa_rank and gpa_ok) else ("❌ Chưa đạt" if gpa_rank else "⚠️ Cần bổ sung")) + " |",
                    f"| 2. Điểm rèn luyện (ĐRL) | {drl_disp} | Khá trở lên (≥ 65; Tốt ≥ 80; Xuất sắc ≥ 90) | "
                    + (f"✅ Đạt mức **{'Tốt' if drl_rank == 'Giỏi' else drl_rank}**" if (drl_rank and drl_ok) else ("❌ Chưa đạt" if drl_rank else "⚠️ Cần bổ sung")) + " |",
                    f"| 3. Số tín chỉ học lần đầu | {tc_disp} | ≥ **{min_tc} tín chỉ** ({'năm thứ nhất' if is_year1 else 'năm 2–4'}, không tính GDTC/GDQP/học lại) | "
                    + ("✅ Đạt" if (tc_val is not None and tc_ok) else ("❌ Thiếu tín chỉ" if tc_val is not None else "⚠️ Cần bổ sung")) + " |",
                    f"| 4. Điểm mọi học phần & Kỷ luật | {course_disp} | Mọi môn ≥ 4,5 (thang 10) & không kỷ luật từ khiển trách | "
                    + ("✅ Đạt" if (course_ok and course_confirmed) else ("❌ Không đạt" if not course_ok else "⚠️ Lưu ý xác nhận")) + " |",
                ]

                failed_reasons: list[str] = []
                if not gpa_ok:
                    failed_reasons.append("điểm học tập dưới mức Khá")
                if not drl_ok:
                    failed_reasons.append("điểm rèn luyện dưới 65 (dưới loại Khá)")
                if not tc_ok:
                    failed_reasons.append(f"số tín chỉ đăng ký ({tc_val}) < {min_tc} tín chỉ")
                if fail_course:
                    failed_reasons.append("có học phần dưới 4,5 / điểm F")
                if disc_hb:
                    failed_reasons.append("bị kỷ luật từ mức khiển trách trở lên")

                if failed_reasons:
                    verdict = (
                        f"**Kết luận:** ❌ **Chưa đủ điều kiện** xét học bổng khuyến khích học tập trong học kỳ này "
                        f"(lý do: {', '.join(failed_reasons)} — theo Điều 5 QĐ 110/QĐ-ĐHKTQD)."
                    )
                elif gpa_rank is None or drl_rank is None:
                    verdict = "**Kết luận:** Cần bổ sung điểm học tập và điểm rèn luyện trước khi xác định mức học bổng."
                else:
                    final_tier = min((gpa_rank, drl_rank), key=lambda r: rank_order[r])
                    tier_rate = {"Xuất sắc": "110% mức Khá", "Giỏi": "105% mức Khá", "Khá": "100% học phí tháng tương ứng"}[final_tier]
                    missing_note = ""
                    if tc_val is None or not course_confirmed:
                        missing_note = " *(Lưu ý kiểm tra đủ số tín chỉ học lần đầu và không có học phần dưới 4,5 hoặc kỷ luật khiển trách trở lên.)*"
                    verdict = (
                        (f"**Kết luận:** Nếu các điều kiện còn thiếu được đáp ứng, mức dự kiến: **Loại {final_tier}** "
                         if missing_note else
                         f"**Kết luận:** ✅ **Đủ điều kiện xét học bổng KKHT** — mức dự kiến: **Loại {final_tier}** ")
                        +
                        f"({tier_rate}, xét theo mức thấp hơn giữa ĐTB và ĐRL theo Điều 5 & Điều 7 QĐ 110/QĐ-ĐHKTQD; "
                        f"kết quả cuối cùng xét từ cao xuống thấp theo quỹ học bổng từng khóa/ngành).{missing_note}"
                    )

                calculation = ""
                if derived_scores:
                    scores = " + ".join(_fmt(mark, 1) for mark in derived_scores)
                    calculation = (f"Điểm xét học bổng: ({scores}) × {credits_per_course} / {derived_credits} "
                                   f"= **{_fmt(gv, 2)}**; chỉ tính các học phần thuộc diện xét.\n\n")
                text = calculation + "\n".join(rows_md) + "\n\n" + verdict
                with tracer.span("s1.score_calc") as sp:
                    sp["detail"] = f"ScholarshipCalc gpa={gpa_rank} drl={drl_rank} tc={tc_val} ok={not failed_reasons}"
                return Answer(
                    text=text,
                    citations=["QD_110_Quy_che_xet_cap_hoc_bong p.4", "QD_110_Quy_che_xet_cap_hoc_bong p.6"],
                    path="S1",
                    intent="fact_lookup",
                    confidence=0.97,
                )

        return None

    def _classify_numeric_score(
        self,
        question: str,
        cohort: int | None,
        tracer: Tracer,
    ) -> Answer | None:
        """Deterministic System-1 symbolic classifier for concrete student score queries.

        Prevents small local LLMs (e.g. qwen2.5:3b) from miscomparing decimal ranges or looping
        on queries like '3.72 tốt nghiệp loại xuất sắc chứ', '3.8 là tốt nghiệp loại gì',
        '85 điểm rèn luyện là loại gì', or '4.3 có qua môn không'.
        """
        q_low = strip_accents(question).lower().strip()
        grade_conversion = re.search(r"\b(?:quy ra|quy doi|chuyen sang)\b", q_low) and re.search(
            r"\b(?:diem chu|thang (?:diem )?4|he 4)\b", q_low
        )
        # Skip questions asking for ranges, schedules, fees, or non-score lookups
        if re.search(
            r"\b(?:tu\s+\d|khac nhau|so sanh|phan biet|canh bao|hoc bong|tin chi|"
            r"lich thi|phong thi|ngay nao|khi nao|hoc phi|chi tieu|thoi han|le phi)\b",
            q_low,
        ) or ("bao nhieu" in q_low and not grade_conversion):
            return None

        # Strip cohort tags, doc numbers, 4-digit years, semester/class/floor ordinals before extracting scores
        scrubbed = re.sub(r"\b(?:khoa\s*k?|k)\s*\d{2}\b", " ", q_low)
        scrubbed = re.sub(r"\b(?:qd|quyet\s+dinh|thong\s+tu|cong\s+van|dieu|khoan)\s*(?:so\s*)?\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:hoc\s*ky|ky|lop|phan\s+thu|tang|cua\s*so|bac|lan|nam\s+hoc)\s*\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b\d+\s*(?:nam|thang|tuan|ngay|gio|phut)\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:19|20)\d{2}\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:thang|he)\s+(?:diem\s+)?(?:4|10|100)\b", " ", scrubbed)
        nums = re.findall(r"(?<!\w)(\d{1,3}(?:[.,]\d{1,3})?)(?!\w)", scrubbed)
        if len(nums) != 1:
            return None
        try:
            score = float(nums[0].replace(",", "."))
        except ValueError:
            return None

        def _fmt(v: float, decimals: int = 2) -> str:
            if decimals == 0:
                return str(int(v)) if v.is_integer() else f"{v:.1f}".replace(".", ",")
            return f"{v:.{decimals}f}".replace(".", ",")

        def _detect_asked_rank(text: str, *, drl: bool = False) -> str | None:
            ranks = (
                (("xuat sac", "xuất sắc"), ("tot", "tốt"), ("gioi", "giỏi"), ("kha", "khá"),
                 ("trung binh", "trung bình"), ("yeu", "yếu"), ("kem", "kém"))
                if drl
                else (("trung binh kha", "trung bình khá"), ("xuat sac", "xuất sắc"), ("gioi", "giỏi"),
                      ("kha", "khá"), ("trung binh", "trung bình"))
            )
            for asc, disp in ranks:
                if asc == "trung binh" and re.search(r"diem\s+trung\s+binh", text):
                    cleaned = re.sub(r"diem\s+trung\s+binh(?:\s+(?:chung|tich luy))?", " ", text)
                    if re.search(r"(?<!\w)trung binh(?!\w)", cleaned):
                        return disp
                elif asc == "tot":
                    cleaned = re.sub(r"tot\s+nghiep", " ", text)
                    if re.search(r"(?<!\w)tot(?!\w)", cleaned):
                        return disp
                elif re.search(rf"(?<!\w){re.escape(asc)}(?!\w)", text):
                    return disp
            return None

        # 1. Điểm rèn luyện (thang 100 — Điều 5, QĐ 1593)
        if "ren luyen" in q_low and 0.0 <= score <= 100.0:
            if score >= 90:
                rank, span_txt = "Xuất sắc", "từ 90 đến 100 điểm"
            elif score >= 80:
                rank, span_txt = "Tốt", "từ 80 đến dưới 90 điểm"
            elif score >= 65:
                rank, span_txt = "Khá", "từ 65 đến dưới 80 điểm"
            elif score >= 50:
                rank, span_txt = "Trung bình", "từ 50 đến dưới 65 điểm"
            elif score >= 35:
                rank, span_txt = "Yếu", "từ 35 đến dưới 50 điểm"
            else:
                rank, span_txt = "Kém", "dưới 35 điểm"

            asked = _detect_asked_rank(q_low, drl=True)
            prefix = ""
            if asked:
                if asked == "giỏi":
                    prefix = (
                        f"Lưu ý: Quy chế đánh giá kết quả rèn luyện của NEU không dùng bậc 'Giỏi' mà dùng bậc 'Tốt' "
                        f"(80 đến dưới 90 điểm). "
                    )
                elif asked == rank.lower():
                    prefix = "Đúng! "
                else:
                    prefix = f"Chưa đúng — không phải loại {asked.title()}. "

            text = (
                f"{prefix}Với **{_fmt(score, 0)} điểm rèn luyện**, kết quả rèn luyện được xếp loại **{rank}** "
                f"({span_txt}, theo Điều 5 Quy chế đánh giá kết quả rèn luyện sinh viên NEU — QĐ 1593)."
            )
            with tracer.span("s1.score_calc") as sp:
                sp["detail"] = f"DRL {score} -> {rank}"
            return Answer(
                text=text,
                citations=["Quy_che_danh_gia_ket_qua_ren_luyen_SV_NEU_2018 p.3"],
                path="S1",
                intent="fact_lookup",
                confidence=0.96,
            )

        # 2. Xếp loại tốt nghiệp / học lực theo GPA thang 4 (QĐ 712 / QĐ 389 / QĐ 1212)
        if (
            0.0 <= score <= 4.0
            and any(k in q_low for k in ("tot nghiep", "xep loai", "gpa", "tich luy", "hoc luc", "bang"))
            and not any(k in q_low for k in ("diem chu", "qua mon", "truot mon", "hoc phan"))
        ):
            s2 = round(score, 2)
            legacy_cohort = cohort is not None and cohort <= 62
            if legacy_cohort:
                if cohort <= 60:
                    reg_label = "QĐ 1212/QĐ-ĐHKTQD (áp dụng khóa K54–K60)"
                    cite = "QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012 p.33"
                else:
                    reg_label = "QĐ 389/QĐ-ĐHKTQD (áp dụng khóa K61–K62)"
                    cite = "389-Quyche-Daotao-Daihoc-K61-62 p.15"
            else:
                reg_label = "QĐ 712/QĐ-ĐHKTQD (quy chế áp dụng từ khóa K67)"
                cite = "QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.20"

            if s2 >= 3.60:
                rank, span_txt = "Xuất sắc", "từ 3,60 đến 4,00"
            elif s2 >= 3.20:
                rank, span_txt = "Giỏi", "từ 3,20 đến 3,59"
            elif s2 >= 2.50:
                rank, span_txt = "Khá", "từ 2,50 đến 3,19"
            elif legacy_cohort and s2 >= 2.25:
                rank, span_txt = "Trung bình khá", "từ 2,25 đến 2,49"
            elif s2 >= 2.00:
                rank = "Trung bình"
                span_txt = "từ 2,00 đến 2,24" if legacy_cohort else "từ 2,00 đến 2,49"
            else:
                rank, span_txt = "Chưa đủ điều kiện tốt nghiệp", "dưới 2,00"

            asked = _detect_asked_rank(q_low, drl=False)
            prefix = ""
            if asked:
                if asked == rank.lower():
                    prefix = "Đúng! "
                else:
                    prefix = f"Chưa đúng (không phải loại {asked.title()}). "

            caveat = (
                " Lưu ý: hạng tốt nghiệp Xuất sắc hoặc Giỏi sẽ bị giảm đi 1 mức nếu khối lượng học phần phải học lại "
                "vượt quá 5% tổng số tín chỉ toàn khóa hoặc sinh viên bị kỷ luật từ mức cảnh cáo trở lên."
                if rank in ("Xuất sắc", "Giỏi")
                else ""
            )
            text = (
                f"{prefix}Với điểm trung bình tích lũy **{_fmt(s2, 2)}** (thang điểm 4), "
                f"sinh viên được xếp loại tốt nghiệp **{rank}** (mức {span_txt} theo {reg_label}).{caveat}"
            )
            with tracer.span("s1.score_calc") as sp:
                sp["detail"] = f"GPA {s2:.2f} (cohort={cohort}) -> {rank}"
            return Answer(
                text=text,
                citations=[cite],
                path="S1",
                intent="fact_lookup",
                confidence=0.96,
            )

        # 3. Quy đổi điểm học phần thang 10 -> điểm chữ & thang 4 (Điều 11, QĐ 712 p.13)
        # Match on accent-preserving lowercase `question.lower()` so polite particle 'ạ' ("được ạ", "là ạ")
        # is NEVER stripped to 'a' and misread as letter grade A.
        asked_letter_m = re.search(
            r"\b(?:được|duoc|đạt|dat|bị|bi|là|la)\s+(?:(?:điểm|diem)(?:\s+(?:chữ|chu))?\s+)?(a\+|b\+|c\+|d\+|[a-df])(?![\w+])",
            question.lower(),
        )
        if (
            (cohort is None or cohort >= QD_712_FIRST_COHORT)
            and 0.0 <= score <= 10.0
            and (
                bool(
                    re.search(
                        r"\b(?:diem\s+chu|qua\s+mon|truot\s+mon|dat\s+mon|thang\s+4|he\s+4|quy\s+doi)\b",
                        q_low,
                    )
                )
                or asked_letter_m is not None
            )
            and not any(
                k in q_low
                for k in (
                    "tot nghiep", "ren luyen", "hoc bong", "toa nha", "nha a",
                    "chuyen can", "giua ky", "giua ki", "qua trinh", "di thi", "du thi", "cam thi",
                )
            )
        ):
            s1 = round(score, 1)
            if s1 >= 9.0:
                letter, gpa4, passed, rng = "A+", "4,0", True, "9,0 đến 10"
            elif s1 >= 8.5:
                letter, gpa4, passed, rng = "A", "4,0", True, "8,5 đến 8,9"
            elif s1 >= 8.0:
                letter, gpa4, passed, rng = "B+", "3,5", True, "8,0 đến 8,4"
            elif s1 >= 7.0:
                letter, gpa4, passed, rng = "B", "3,0", True, "7,0 đến 7,9"
            elif s1 >= 6.5:
                letter, gpa4, passed, rng = "C+", "2,5", True, "6,5 đến 6,9"
            elif s1 >= 5.5:
                letter, gpa4, passed, rng = "C", "2,0", True, "5,5 đến 6,4"
            elif s1 >= 5.0:
                letter, gpa4, passed, rng = "D+", "1,5", True, "5,0 đến 5,4"
            elif s1 >= 4.5:
                letter, gpa4, passed, rng = "D", "1,0", True, "4,5 đến 4,9"
            else:
                letter, gpa4, passed, rng = "F", "0,0", False, "dưới 4,5"

            prefix = ""
            if asked_letter_m is not None:
                asked_g = asked_letter_m.group(1).upper()
                if asked_g == letter:
                    prefix = "Đúng! "
                else:
                    prefix = f"Chưa đúng (không phải điểm {asked_g}). "

            status = "Đạt (qua môn)" if passed else "Không đạt (trượt môn — cần thi lại/học lại)"
            text = (
                f"{prefix}Với điểm học phần **{_fmt(s1, 1)}** (thang điểm 10, khoảng {rng}), quy đổi theo Điều 11 "
                f"QĐ 712/QĐ-ĐHKTQD là điểm chữ **{letter}** — tương đương **{gpa4}** (thang điểm 4) — **{status}**."
            )
            with tracer.span("s1.score_calc") as sp:
                sp["detail"] = f"Grade10 {s1:.1f} -> {letter} ({gpa4})"
            return Answer(
                text=text,
                citations=["QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.13"],
                path="S1",
                intent="fact_lookup",
                confidence=0.96,
            )

        return None

    def _lookup_letter_grade(
        self,
        question: str,
        cohort: int | None,
        tracer: Tracer,
    ) -> Answer | None:
        """Deterministic System-1 lookup for NEU course letter-grade conversion & pass/fail thresholds.

        Handles queries where single-letter tokens (A, B, C, D, F) would otherwise be swamped in BM25
        by legal clause markers ('a)', 'b)'), e.g. 'bao nhiêu điểm thì được A', 'mấy điểm được B+',
        'điểm C là bao nhiêu điểm', 'bao nhiêu điểm thì bị F', 'bao nhiêu điểm thì qua môn'.
        The grade conversion table is identical across QĐ 712 (K67+), QĐ 389 (K61–K62), and QĐ 1212 (K54–K60).
        """
        q_low = strip_accents(question).lower().strip()
        # Exclude unrelated domains, legal clause references ("điểm a khoản 1"), comparisons, and procedures
        if re.search(
            r"\b(?:ren luyen|tot nghiep|hoc bong|tuyen sinh|xet tuyen|to hop|khoi\s+[a-d]|"
            r"toa\s*nha|nha\s+a|phong\s+[a-f]|chung chi|tieng anh|ngoai ngu|vstep|ielts|toeic|acca|"
            r"chuyen\s*can|giua\s*k[yi]|qua\s+trinh|cam\s+thi|di\s+thi|du\s+thi|"
            r"khac nhau|so sanh|phan biet|khoan\s+\d|dieu\s+\d|hoc phi|tin chi|"
            r"onegate|dang nhap|man hinh|microsoft|mat khau|tai khoan|xac nhan sinh vien|"
            r"hoc lai|thi lai|cai thien|canh bao|huy|bao luu|mien|rut|tra no|phuc khao|thu tuc|"
            r"lam sao|lam gi|nhu the nao|the nao|kieu gi|co duoc|co bi|co phai hoc)\b",
            q_low,
        ):
            return None

        # Skip if the user provided a concrete numeric score (handled by _classify_numeric_score)
        scrubbed = re.sub(r"\b(?:khoa\s*k?|k)\s*\d{2}\b", " ", q_low)
        scrubbed = re.sub(r"\b(?:qd|quyet\s+dinh|dieu|khoan)\s*(?:so\s*)?\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:thang|he)\s+(?:diem\s+)?(?:4|10|100)\b", " ", scrubbed)
        if re.search(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)", scrubbed):
            return None

        if cohort is not None and cohort <= 60:
            reg_label = "Điều 5 QĐ 1212/QĐ-ĐHKTQD (áp dụng khóa K54–K60)"
            cite_pass = "QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012 p.6"
            cite_fail = "QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012 p.7"
        elif cohort is not None and cohort in (61, 62):
            reg_label = "Điều 18 QĐ 389/QĐ-ĐHKTQD (áp dụng khóa K61–K62)"
            cite_pass = cite_fail = "389-Quyche-Daotao-Daihoc-K61-62 p.12"
        else:
            reg_label = "Điều 11 QĐ 712/QĐ-ĐHKTQD"
            cite_pass = cite_fail = "QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.13"

        grade_table: dict[str, tuple[str, str, bool]] = {
            "A+": ("từ 9,0 đến 10", "4,0", True),
            "A": ("từ 8,5 đến 8,9", "4,0", True),
            "B+": ("từ 8,0 đến 8,4", "3,5", True),
            "B": ("từ 7,0 đến 7,9", "3,0", True),
            "C+": ("từ 6,5 đến 6,9", "2,5", True),
            "C": ("từ 5,5 đến 6,4", "2,0", True),
            "D+": ("từ 5,0 đến 5,4", "1,5", True),
            "D": ("từ 4,5 đến 4,9", "1,0", True),
            "F": ("dưới 4,5", "0,0", False),
        }

        inquiry_cue = re.search(
            r"\b(?:bao nhieu|may|khoang nao|tu\s+dau|la gi|thang\s*(?:diem\s*)?(?:10|4)|"
            r"he\s*(?:10|4)|quy doi|bang|tuong duong|toi thieu|duoi|tren|can|de)\b",
            q_low,
        )
        if not inquiry_cue:
            return None

        # Sub-case A: Specific letter grade (A+, A, B+, B, C+, C, D+, D, F)
        # Match against accent-preserving lowercase `question.lower()` so Vietnamese polite particles
        # ('được ạ', 'được à') are NEVER stripped to 'duoc a' and misclassified as letter grade A!
        q_orig_low = question.lower()
        m_grades = re.findall(
            r"(?:\b(?:được|duoc|đạt|dat|bị|bi|dính|dinh|lấy|lay|ăn|an|(?:điểm|diem)(?:\s+(?:chữ|chu))?|mức|muc|chữ|chu)\s+)"
            r"(a\+|b\+|c\+|d\+|[a-df])(?![\w+])",
            q_orig_low,
        )
        if not m_grades and "diem" in q_low:
            m_grades = re.findall(
                r"(?:^|(?<=\s))(A\+|B\+|C\+|D\+|[A-DF])(?=\s+(?:là|la|thì|thi|bằng|bang|tương\s+đương|tuong\s+duong|quy\s+đổi|quy\s+doi|cần|can|từ|tu|dưới|duoi)\b)",
                question,
            )
        unique_grades = list(dict.fromkeys(g.upper() for g in m_grades))
        if len(unique_grades) == 1 and unique_grades[0] in grade_table:
            g = unique_grades[0]
            rng10, gpa4, passed = grade_table[g]
            status = "Loại đạt (qua môn)" if passed else "Loại không đạt (trượt môn)"
            extra = (
                " (Lưu ý: từ **9,0 đến 10** là điểm chữ **A+**, cũng tương đương **4,0** thang điểm 4.)"
                if g == "A"
                else ""
            )
            text = (
                f"Theo bảng quy đổi điểm học phần tại {reg_label}, điểm chữ **{g}** ứng với "
                f"thang điểm 10 **{rng10}** — tương đương **{gpa4}** theo thang điểm 4 (**{status}**).{extra}"
            )
            with tracer.span("s1.grade_table") as sp:
                sp["detail"] = f"Letter {g} -> {rng10} (GPA {gpa4})"
            return Answer(
                text=text,
                citations=[cite_pass if passed else cite_fail],
                path="S1",
                intent="fact_lookup",
                confidence=0.95,
            )

        # Sub-case B: Pass / fail threshold ("bao nhiêu điểm thì qua môn" / "dưới bao nhiêu điểm thì trượt môn")
        if (
            not unique_grades
            and "diem" in q_low
            and re.search(r"\b(?:qua mon|dat mon|truot mon|rot mon|tach mon|khong dat)\b", q_low)
        ):
            text = (
                f"Theo bảng quy đổi điểm học phần tại {reg_label}, điểm học phần đạt (qua môn) là "
                f"**từ 4,5 trở lên** theo thang điểm 10 (tương ứng từ điểm chữ **D — 1,0** thang điểm 4 trở lên); "
                f"**dưới 4,5** là điểm chữ **F (0,0)** — loại không đạt (trượt môn)."
            )
            with tracer.span("s1.grade_table") as sp:
                sp["detail"] = "Pass/fail threshold -> >= 4.5 (D) / < 4.5 (F)"
            return Answer(
                text=text,
                citations=[cite_pass],
                path="S1",
                intent="fact_lookup",
                confidence=0.95,
            )

        return None

    @staticmethod
    def _is_action_or_situational_query(q_low: str) -> bool:
        """True when a query asks what to do / how to handle a situation (not just a bare unit contact lookup)."""
        return bool(
            re.search(
                r"\b(?:can lam gi|phai lam gi|nen lam gi|thi lam gi|lam gi\s+(?:de|bay gio|day|a)|"
                r"lam sao|nhu the nao|khac phuc|xu ly|cach nao|co duoc\b[^?]{0,40}\bkhong|"
                r"co bi\b[^?]{0,40}\bkhong|co phai\b[^?]{0,40}\bkhong)\b",
                q_low,
            )
        )

    def _find_official_contact(self, question: str):
        """Find the best-matching OfficialContact from `official_contacts.json` (score >= 0.55), or None."""
        q_low = strip_accents(question).lower()
        contact_cue = re.search(
            r"\b(?:thong tin lien he|thong tin lien lac|lien he|lien lac|email|mail|dien thoai|so may|sdt|hotline|tong dai|dia chi|website|thay co nao|bo phan nao)\b",
            q_low,
        )
        if not contact_cue:
            return None
        # Nếu câu hỏi hỏi về chuyên viên/giảng viên cụ thể hoặc thủ tục học vụ riêng lẻ, ưu tiên tra quy trình
        if re.search(
            r"\b(?:chuyen vien|giang vien|ca nhan|di dong|rieng|bao luu|hoan thi|chuyen truong|chuyen nganh|thoi hoc|hoc ghep|dang ky hoc|lop rieng|huy dang ky)\b",
            q_low,
        ):
            return None

        from quycheneu.guardrails.pii import load_official_contacts

        contacts = load_official_contacts()
        if not contacts:
            return None

        q_clean = self._strip_accents(q_low)
        noise = frozenset({
            "thong", "tin", "lien", "he", "lac", "email", "mail", "dia", "chi", "so", "dien", "thoai",
            "sdt", "hotline", "tong", "dai", "may", "website", "cua", "cho", "toi", "minh", "em", "xin",
            "hoi", "biet", "dai", "hoc", "kinh", "te", "quoc", "dan", "neu", "truong", "la", "gi", "nao", "phong", "vien",
        })
        q_toks = {t for t in norm_set(q_clean) if t not in noise}
        if not q_toks:
            return None

        unit_aliases: list[tuple[str, tuple[str, ...]]] = [
            ("quan ly dao tao", ("qldt", "quan ly dao tao", "phong dao tao", "tuyen sinh")),
            ("cong tac chinh tri", ("ctsv", "ctctqlsv", "cong tac sinh vien", "quan ly sinh vien", "cong tac chinh tri")),
            ("tien tien", ("aep", "tien tien", "chat luong cao", "pohe")),
            ("dao tao tu xa", ("dttx", "tu xa")),
            ("sau dai hoc", ("sdh", "sau dai hoc", "thac si", "tien si", "cao hoc")),
            ("khao thi", ("khao thi", "dam bao chat luong")),
            ("tai chinh", ("tckt", "tai chinh", "ke toan", "hoc phi")),
            ("thanh tra", ("thanh tra", "phap che")),
            ("bo giao duc", ("bo giao duc", "bgddt", "moet", "vu giao duc dai hoc")),
        ]

        best_score = 0.0
        best_contact = None
        for c in contacts:
            u_clean = self._strip_accents(c.unit.lower())
            # Tránh khớp nhầm đơn vị chuyên biệt (Sau đại học / Từ xa / AEP) khi câu hỏi chỉ viết chung "phòng đào tạo"
            if "sau dai hoc" in u_clean and not any(
                k in q_clean for k in ("sdh", "sau dai hoc", "thac si", "tien si", "cao hoc")
            ):
                continue
            if "dao tao tu xa" in u_clean and not any(k in q_clean for k in ("dttx", "tu xa")):
                continue
            u_toks = {t for t in norm_set(u_clean) if t not in noise}
            score = overlap_f1(q_toks, u_toks)
            if q_toks and u_toks:
                common = len(q_toks & u_toks)
                if common >= 2:
                    score = max(score, 0.85 * (common / len(u_toks)) + 0.15 * score)
            for key_phrase, aliases in unit_aliases:
                if key_phrase in u_clean and any(re.search(rf"\b{re.escape(a)}\b", q_clean) for a in aliases):
                    score = max(score, 0.96)
            if score > best_score:
                best_score = score
                best_contact = c

        if best_contact is None or best_score < 0.55:
            return None
        return best_contact, best_score

    def _official_contact_chunk(self, question: str):
        """Provide the matched official NEU unit contact as an extra grounded reference chunk for System 2
        when a multi-part situational query asks both 'what to do' and 'who to contact'.
        """
        from quycheneu.types import Chunk

        found = self._find_official_contact(question)
        if found is None:
            return None
        c, _ = found
        parts = [f"Thông tin liên hệ công vụ chính thức — {c.unit}:"]
        if c.emails:
            parts.append(f"Email: {', '.join(c.emails)}")
        if c.phones:
            parts.append(f"Điện thoại/Hotline: {', '.join(c.phones)}")
        if c.website:
            parts.append(f"Website: {c.website}")
        if c.address:
            parts.append(f"Địa chỉ: {c.address}")
        src = c.source or "official_contacts.json"
        return Chunk(
            id=-150,
            doc_id=0,
            doc_title="Danh mục liên hệ công vụ chính thức",
            page=0,
            text="; ".join(parts),
            kind="library",
            label=f"Danh mục liên hệ công vụ chính thức ({src})",
        )

    def _match_official_contact(self, question: str, p_route: float, tau: float) -> Answer | None:
        """Tra cứu trực tiếp Danh mục liên hệ công vụ chính thức (`official_contacts.json`) ở System 1."""
        q_low = strip_accents(question).lower()
        # Nếu câu hỏi có vế tình huống/hướng xử lý ("em cần làm gì", "khắc phục"...), KHÔNG chặn ở S1 —
        # chuyển sang System 2 (kèm thẻ liên hệ công vụ) để trả lời đủ cả 2 ý.
        if self._is_action_or_situational_query(q_low):
            return None
        found = self._find_official_contact(question)
        if found is None:
            return None
        best_contact, best_score = found
        p = min(1.0, max(p_route, 0.85) * min(1.0, best_score * 1.1))
        if p < tau:
            return None

        lines = [f"Thông tin liên hệ công vụ chính thức — {best_contact.unit}:"]
        if best_contact.emails:
            lines.append(f"• Email: {', '.join(best_contact.emails)}")
        if best_contact.phones:
            lines.append(f"• Điện thoại / Hotline: {', '.join(best_contact.phones)}")
        if best_contact.website:
            lines.append(f"• Website: {best_contact.website}")
        if best_contact.address:
            lines.append(f"• Địa chỉ: {best_contact.address}")
        src = best_contact.source or "official_contacts.json"
        cite = [f"Danh mục liên hệ công vụ chính thức ({src})"]
        return Answer(text="\n".join(lines), citations=cite, path="S1", intent="fact_lookup", confidence=p)

    def _fast_path(self, question: str, intent: str, p_route: float, tracer: Tracer,
                   tau: float, *, session_id: str | None = None,
                   cohort: int | None = None) -> Answer | None:
        if intent == "fact_lookup":
            # Ưu tiên tra cứu trực tiếp Danh mục liên hệ công vụ chính thức (official_contacts.json)
            contact_ans = self._match_official_contact(question, p_route, tau)
            if contact_ans is not None:
                with tracer.span("s1.contacts_lookup") as s:
                    s["detail"] = f"matched official contact → p={contact_ans.confidence:.2f}"
                return contact_ans

            cohorts = detect_cohorts(question) or ([cohort] if cohort is not None else [])
            if any(c < QD_712_FIRST_COHORT for c in cohorts) or len(cohorts) > 1:
                return None
            if any(detect_explicit_doc_or_year(question)) or _GRADE_EXCEPTION.search(strip_accents(question).lower()):
                return None
            with tracer.span("s1.facts_lookup") as s:
                m = match_fact(question, [
                    fact for fact in self.db.all_facts(session_id=session_id) if fact.validity_status == "active"
                ])
                p = p_route * m.score if m else 0.0
                s["detail"] = (f"'{m.fact.attribute}' match={m.score:.2f} → p={p:.2f}" if m else "no match")
            if m and p >= tau:
                f = m.fact
                return Answer(text=f"{f.attribute}: {f.value}", citations=[f"{f.doc_title} p.{f.page}"],
                              path="S1", intent=intent, confidence=p)
        elif intent == "fetch_doc":
            with tracer.span("s1.fetch_doc") as s:
                answer = self._fetch(question, p_route, tau, session_id=session_id)
                s["detail"] = answer.text if answer else "no confident document match"
            return answer
        return None

    @staticmethod
    def _strip_accents(text: str) -> str:
        return strip_accents(text)

    def _fetch(self, question: str, p_route: float, tau: float, *,
               session_id: str | None = None) -> Answer | None:
        fetch_noise = frozenset({
            "gui", "mo", "tai", "xuong", "lay", "xuat", "xem", "xin", "cho", "minh", "toi", "em",
            "giup", "ban", "goc", "file", "tep", "tai", "lieu", "van", "download", "open", "send",
        })
        q_raw = self._strip_accents(question).replace("_", " ").lower()
        q = {t for t in norm_set(q_raw, drop_generic=True) if t not in fetch_noise}
        if not q:
            return None

        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", q_raw))
        candidates = []
        for d in self.db.list_documents(session_id=session_id):
            doc_num = d["doc_number"] or ""
            haystack = self._strip_accents(f"{d['title']} {doc_num} {d['doc_type']}".replace("_", " ")).lower()
            d_toks = norm_set(haystack)
            aud_toks = norm_set(self._strip_accents(d["audience"] or "").lower())
            ext_toks = d_toks | aud_toks
            score = overlap_f1(q, d_toks)
            doc_num_matched = False
            # Boost exact decision number match với ranh giới số (tránh khớp '18' trong '2018' hay '10' trong 'thang điểm 10')
            if doc_num:
                num_digits = doc_num.split("/")[0].strip()
                if num_digits.isdigit():
                    n_int = int(num_digits)
                    prefixed_rx = rf"\b(?:quyet\s+dinh|qd|thong\s+tu|tt|cong\s+van|cv|chi\s+thi|so)\s*(?:so\s*)?0*{n_int}(?!\d)"
                    standalone_rx = rf"(?<!\d)0*{n_int}(?!\d)"
                    if re.search(prefixed_rx, q_raw):
                        score = max(score, 0.90)
                        doc_num_matched = True
                    elif len(num_digits) >= 3 and re.search(standalone_rx, q_raw):
                        score = max(score, 0.90)
                        doc_num_matched = True
                    elif len(num_digits) <= 2 and len(q & d_toks) >= 2 and re.search(standalone_rx, q_raw):
                        score = max(score, 0.85)
                        doc_num_matched = True
            # Boost strong recall of query words inside title (and audience when title already overlaps)
            if q and d_toks:
                common_title = len(q & d_toks)
                recall_title = common_title / len(q)
                recall_ext = len(q & ext_toks) / len(q)
                if (recall_title >= 0.75 and common_title >= 2) or (recall_title >= 0.60 and common_title >= 3):
                    score = max(score, 0.85 * recall_title + 0.15 * score)
                if common_title >= 2 and recall_ext >= 0.75:
                    score = max(score, 0.80 * recall_ext + 0.20 * score)
            # Khi câu hỏi nêu rõ năm ban hành (VD: 2018, 2021, 2025), phạt văn bản khác năm trừ khi trùng số hiệu
            if q_years and not doc_num_matched:
                eff_yr = (d["effective_date"] or "")[:4]
                doc_years = set(re.findall(r"\b(?:19|20)\d{2}\b", haystack))
                if eff_yr.isdigit():
                    doc_years.add(eff_yr)
                if doc_years and not (q_years & doc_years):
                    score *= 0.4
            is_active = 1 if (d["validity_status"] or "active") == "active" else 0
            candidates.append((score, is_active, d))

        candidates.sort(key=lambda x: (-x[0], -x[1]))
        if not candidates or candidates[0][0] == 0:
            return None
        score, _, doc = candidates[0]
        if len(candidates) > 1 and candidates[1][0] >= score - 1e-6 and candidates[1][1] == candidates[0][1]:
            score *= 0.5
        p = p_route * min(1.0, score * 1.25)
        if p < tau:
            return None
        cite = [f"{doc['title']} (document)"]
        if not doc["vault_file"]:
            return Answer(text=f"Đã tìm thấy văn bản '{doc['title']}' ({doc['doc_number'] or doc['doc_type']}): {doc['path']}",
                          citations=cite, path="S1", intent="fetch_doc", confidence=p, attachment=doc["path"])
        try:
            data = self.vault.get(doc["vault_file"])
        except VaultLockedError:
            return Answer(text=f"Found '{doc['title']}', but the vault is locked. Set QUYCHENEU_PASSPHRASE.",
                          citations=cite, path="S1", intent="fetch_doc", confidence=p)
        out_dir = (
            self.settings.data_dir / "exports" / self._session_export_dir(doc["session_id"])
            if doc["session_id"] else self.settings.data_dir / "exports"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{doc['title']}{Path(doc['path']).suffix}"
        out.write_bytes(data)
        self.db.audit("fetch", f"decrypted {doc['title']} to {out}")
        return Answer(text=f"Here is '{doc['title']}' (decrypted copy): {out}", citations=cite, path="S1",
                      intent="fetch_doc", confidence=p, attachment=str(out))
