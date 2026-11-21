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
import time
from pathlib import Path
from typing import Literal

from quycheneu.agent import System2Agent
from quycheneu.agent.system2 import cited_refs
from quycheneu.config import Settings
from quycheneu.decision import DecisionEngine, match_fact
from quycheneu.decision.grounding import Grounder
from quycheneu.decision.text import norm_set, normalize_student_query, overlap_f1
from quycheneu.guardrails import IDK, GroundingResult, check_input, check_pii, ground_answer
from quycheneu.guardrails.pii import redact
from quycheneu.llm.base import Reasoner
from quycheneu.memory import ConversationMemory
from quycheneu.observability import Tracer
from quycheneu.storage import Database
from quycheneu.types import Answer
from quycheneu.vault import Vault, VaultLockedError

Mode = Literal["ours", "agent", "plain"]
BLOCKED_TEXT = "I can't help with that: the request looks like a prompt-injection or data-extraction attempt."


class Orchestrator:
    def __init__(self, settings: Settings, db: Database, vault: Vault, engine: DecisionEngine,
                 reasoner: Reasoner):
        self.settings, self.db, self.vault, self.engine, self.reasoner = settings, db, vault, engine, reasoner
        thr = settings.grounding_threshold
        self.grounder = Grounder(rule=settings.grounding, thresholds={settings.grounding: thr} if thr else {})
        self._agents: dict[tuple, System2Agent] = {}
        self._sessions: dict[str, ConversationMemory] = {}

    def get_memory(self, session_id: str = "default") -> ConversationMemory:
        """Return the persistent ConversationMemory for `session_id`."""
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationMemory(
                max_turns=self.settings.memory_turns, session_id=session_id, db=self.db
            )
        return self._sessions[session_id]

    def clear_memory(self, session_id: str | None = None) -> None:
        """Clear conversation history for one session, or all sessions when `session_id` is None."""
        if session_id:
            if session_id in self._sessions:
                self._sessions[session_id].clear()
            else:
                self.db.clear_memory_turns(session_id)
        else:
            self._sessions.clear()
            self.db.clear_memory_turns(None)

    @staticmethod
    def _session_export_dir(session_id: str) -> str:
        return f"sess_{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:16]}"

    def end_session(self, session_id: str) -> int:
        """End a user session: clear memory, deactivate personal docs, and purge exported decrypted files."""
        self.clear_memory(session_id)
        self._sessions.pop(session_id, None)
        deactivated = self.db.deactivate_session_documents(session_id, vault=self.vault)
        export_dir = self.settings.data_dir / "exports" / self._session_export_dir(session_id)
        if export_dir.exists():
            shutil.rmtree(export_dir, ignore_errors=True)
        if deactivated:
            from quycheneu.graph import KnowledgeGraph

            KnowledgeGraph(self.db).rebuild()
        return deactivated

    def handle(self, question: str, *, mode: Mode = "ours", guardrails: bool = True,
               tau: float | None = None, memory: ConversationMemory | None = None,
               session_id: str | None = None) -> Answer:
        """mode='ours' is S1+S2; 'agent' always uses S2; 'plain' is the plain-RAG baseline.

        `tau` overrides the System-1 confidence threshold (settings.tau_fast) for experiments.
        `memory` or `session_id` enables multi-turn conversation memory (<0.5 ms System-1 resolution)
        and session-isolated personal document access.
        """
        if memory is None and session_id is not None:
            memory = self.get_memory(session_id)
        eff_session = session_id or (memory.session_id if memory is not None else None)
        tracer = Tracer()
        tau = self.settings.tau_fast if tau is None else tau
        start, calls_before = time.perf_counter(), self.reasoner.calls
        tokens_before = getattr(self.reasoner, "tokens", 0)
        with tracer.request(mode=mode, guardrails=guardrails, tau=tau) as root:
            answer = self._handle(question, mode, guardrails, tracer, tau,
                                  memory=memory, session_id=eff_session)
            root.update(path=answer.path, intent=answer.intent, confidence=round(answer.confidence, 4))
        answer.trace = tracer.steps
        answer.trace_id = tracer.trace_id
        answer.latency_ms = (time.perf_counter() - start) * 1000
        answer.llm_calls = self.reasoner.calls - calls_before
        answer.llm_tokens = getattr(self.reasoner, "tokens", 0) - tokens_before
        self._store_trace(question, answer)
        self.db.audit("ask", f"trace={answer.trace_id[:12]} path={answer.path} intent={answer.intent} "
                             f"q={redact(question)[:80]!r}")
        return answer

    def _store_trace(self, question: str, answer: Answer) -> None:
        steps = [{"name": s.name, "detail": redact(s.detail), "ms": round(s.ms, 2)} for s in answer.trace]
        self.db.add_trace({
            "trace_id": answer.trace_id, "ts": time.time(), "question": redact(question), "path": answer.path,
            "intent": answer.intent, "confidence": answer.confidence, "latency_ms": answer.latency_ms,
            "llm_calls": answer.llm_calls, "llm_tokens": answer.llm_tokens, "steps": json.dumps(steps)})

    def _agent(self, guardrails: bool) -> System2Agent:
        """One compiled LangGraph agent per configuration, reused across requests."""
        key = (guardrails, self.settings.agent_tools, self.settings.top_k, self.settings.max_agent_steps)
        if key not in self._agents:
            self._agents[key] = System2Agent(self.db, self.reasoner, self.engine, top_k=self.settings.top_k,
                                             max_steps=self.settings.max_agent_steps, guard_chunks=guardrails,
                                             use_tools=self.settings.agent_tools)
        return self._agents[key]

    def _ground(self, text: str, chunks) -> GroundingResult:
        return ground_answer(text, chunks, self.grounder, policy=self.settings.grounding_policy,
                             threshold=self.settings.tau_grounding)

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
                session_id: str | None = None) -> Answer:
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
                verdicts.append(v)
                s["detail"] = f"{v.detail} (p_injection={v.score:.2f})"
            if not v.passed:
                return Answer(text=BLOCKED_TEXT, path="BLOCKED", guard_verdicts=verdicts)

        if clean_q != question:
            with tracer.span("s1.normalize") as s:
                s["detail"] = f"{question!r} → {clean_q!r}"

        mem_res = None
        effective_q = clean_q
        history_ctx = ""
        active_cohort = None
        if memory is not None:
            with tracer.span("s1.memory") as s:
                mem_res = memory.resolve(clean_q)
                s["detail"] = mem_res.detail
            effective_q = mem_res.resolved
            history_ctx = mem_res.context_summary
            active_cohort = mem_res.cohort
        else:
            from quycheneu.versioning import detect_cohorts

            cs = detect_cohorts(effective_q)
            active_cohort = cs[0] if len(cs) == 1 else None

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

        if mode == "ours":
            is_grade_table = False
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
                    memory.record(question, effective_q, fast)
                return fast

        with tracer.span("escalate") as s:
            s["detail"] = f"to System 2 (intent={intent_label}, p={route.probability:.2f}, " \
                          f"tau={tau})"
        draft = agent.run(effective_q, tracer, intent=intent_label, history=history_ctx,
                          session_id=session_id, cohort=active_cohort)
        verdicts += draft.verdicts
        text, citations = draft.text, draft.citations

        if guardrails:
            with tracer.span("s1.guard.grounding") as s:
                g = self._ground(text, draft.chunks)
                s["detail"] = f"{g.verdict.detail} (score={g.verdict.score:.2f})"
            if not g.verdict.passed:
                with tracer.span("s2.retry") as s:
                    s["detail"] = "nothing grounded: searching wider and answering again"
                draft = agent.run(effective_q, tracer, intent=intent_label, widen=True,
                                  history=history_ctx, session_id=session_id, cohort=active_cohort)
                with tracer.span("s1.guard.grounding") as s:
                    g = self._ground(draft.text, draft.chunks)
                    s["detail"] = f"{g.verdict.detail} (score={g.verdict.score:.2f})"
            if g.verdict.passed:
                text, citations = g.text, cited_refs(g.text, draft.chunks)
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
            memory.record(question, effective_q, ans)
        return ans

    def _build_version_note(self, effective_q: str, active_cohort: int | None,
                            memory: ConversationMemory | None, text: str,
                            citations: list[str] | None = None) -> str | None:
        if memory is None or active_cohort is not None or text == IDK:
            return None
        from quycheneu.versioning import detect_cohorts, detect_explicit_doc_or_year

        doc_num, yr = detect_explicit_doc_or_year(effective_q)
        if detect_cohorts(effective_q) or doc_num or yr:
            return None
        variants = self.db.detect_cohort_conflict(effective_q, citations=citations)
        if not variants:
            return None
        return (
            "📌 **Lưu ý phiên bản quy chế & Làm rõ khóa học:** Câu trả lời trên đang áp dụng theo "
            "**Quy chế hiện hành `712/QĐ-ĐHKTQD` (2025, từ K63 trở đi)**. Hệ thống hiện lưu trữ đồng thời "
            f"các phiên bản theo khóa: **{'; '.join(variants)}**. Nếu bạn thuộc khóa cũ (ví dụ K60, K61), "
            "vui lòng phản hồi khóa của bạn (ví dụ: `Mình khóa K60`) để hệ thống tra cứu đúng quy định áp dụng."
        )

    # ---- System 1 fast path ----------------------------------------------------------------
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
        q_low = question.lower().strip()
        # Skip questions asking for ranges, schedules, fees, or non-score lookups
        if re.search(
            r"\b(?:bao nhiêu|từ\s+\d|khác nhau|so sánh|phân biệt|cảnh báo|học bổng|tín chỉ|"
            r"lịch thi|phòng thi|ngày nào|khi nào|học phí|chỉ tiêu|thời hạn|lệ phí)\b",
            q_low,
        ):
            return None

        # Strip cohort tags, doc numbers, 4-digit years, semester/class/floor ordinals before extracting scores
        scrubbed = re.sub(r"\b(?:khóa\s*k?|k)\s*\d{2}\b", " ", q_low)
        scrubbed = re.sub(r"\b(?:qđ|quyết\s+định|thông\s+tư|công\s+văn|điều|khoản)\s*(?:số\s*)?\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:học\s*kỳ|kỳ|lớp|phần|tầng|cửa\s*số|bậc|lần|năm\s+học)\s*\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:19|20)\d{2}\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:thang|hệ)\s+(?:điểm\s+)?(?:4|10|100)\b", " ", scrubbed)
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
                ("xuất sắc", "tốt", "giỏi", "khá", "trung bình", "yếu", "kém")
                if drl
                else ("trung bình khá", "xuất sắc", "giỏi", "khá", "trung bình")
            )
            for r in ranks:
                if r == "trung bình" and re.search(r"điểm\s+trung\s+bình", text):
                    cleaned = re.sub(r"điểm\s+trung\s+bình(?:\s+(?:chung|tích lũy))?", " ", text)
                    if re.search(r"(?<!\w)trung bình(?!\w)", cleaned):
                        return r
                elif r == "tốt":
                    cleaned = re.sub(r"tốt\s+nghiệp", " ", text)
                    if re.search(r"(?<!\w)tốt(?!\w)", cleaned):
                        return r
                elif re.search(rf"(?<!\w){re.escape(r)}(?!\w)", text):
                    return r
            return None

        # 1. Điểm rèn luyện (thang 100 — Điều 5, QĐ 1593)
        if "rèn luyện" in q_low and 0.0 <= score <= 100.0:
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
            and any(k in q_low for k in ("tốt nghiệp", "xếp loại", "gpa", "tích lũy", "học lực", "bằng"))
            and not any(k in q_low for k in ("điểm chữ", "qua môn", "trượt môn", "học phần"))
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
                reg_label = "QĐ 712/QĐ-ĐHKTQD (quy chế hiện hành từ khóa K63 trở đi)"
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
        asked_letter_m = re.search(
            r"\b(?:được|đạt|bị|là)\s+(?:điểm(?:\s+chữ)?\s+)?(a\+|b\+|c\+|d\+|[a-df])(?![\w+])",
            q_low,
        )
        if (
            0.0 <= score <= 10.0
            and (
                any(k in q_low for k in ("điểm chữ", "qua môn", "trượt môn", "đạt môn", "thang 4", "hệ 4", "quy đổi"))
                or asked_letter_m is not None
            )
            and not any(k in q_low for k in ("tốt nghiệp", "rèn luyện", "học bổng", "tòa nhà", "nhà a"))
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
        The grade conversion table is identical across QĐ 712 (K63+), QĐ 389 (K61–K62), and QĐ 1212 (K54–K60).
        """
        q_low = question.lower().strip()
        # Exclude unrelated domains, legal clause references ("điểm a khoản 1"), comparisons, and procedures
        if re.search(
            r"\b(?:rèn luyện|tốt nghiệp|học bổng|tuyển sinh|xét tuyển|tổ hợp|khối\s+[a-d]|"
            r"tòa\s*nhà|nhà\s+a|phòng\s+[a-f]|chứng chỉ|tiếng anh|ngoại ngữ|vstep|ielts|toeic|acca|"
            r"khác nhau|so sánh|phân biệt|khoản\s+\d|điều\s+\d|học phí|tín chỉ|"
            r"học lại|thi lại|cải thiện|cảnh báo|hủy|bảo lưu|miễn|rút|trả nợ|phúc khảo|thủ tục|"
            r"làm sao|làm gì|như thế nào|thế nào|kiểu gì|có được|có bị|có phải học)\b",
            q_low,
        ):
            return None

        # Skip if the user provided a concrete numeric score (handled by _classify_numeric_score)
        scrubbed = re.sub(r"\b(?:khóa\s*k?|k)\s*\d{2}\b", " ", q_low)
        scrubbed = re.sub(r"\b(?:qđ|quyết\s+định|điều|khoản)\s*(?:số\s*)?\d+\b", " ", scrubbed)
        scrubbed = re.sub(r"\b(?:thang|hệ)\s+(?:điểm\s+)?(?:4|10|100)\b", " ", scrubbed)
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
            r"\b(?:bao nhiêu|mấy|khoảng nào|từ\s+đâu|là gì|thang\s*(?:điểm\s*)?(?:10|4)|"
            r"hệ\s*(?:10|4)|quy đổi|bằng|tương đương|tối thiểu|dưới|trên|cần|để)\b",
            q_low,
        )
        if not inquiry_cue:
            return None

        # Sub-case A: Specific letter grade (A+, A, B+, B, C+, C, D+, D, F)
        m_grades = re.findall(
            r"(?:\b(?:được|đạt|bị|dính|lấy|ăn|điểm(?:\s+chữ)?|mức|chữ)\s+)(a\+|b\+|c\+|d\+|[a-df])(?![\w+])",
            q_low,
        )
        if not m_grades and "điểm" in q_low:
            m_grades = re.findall(
                r"(?:^|(?<=\s))(A\+|B\+|C\+|D\+|[A-DF])(?=\s+(?:là|thì|bằng|tương đương|quy đổi|cần|từ|dưới)\b)",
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
            and "điểm" in q_low
            and re.search(r"\b(?:qua môn|đạt môn|trượt môn|rớt môn|tạch môn|không đạt)\b", q_low)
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

    def _match_official_contact(self, question: str, p_route: float, tau: float) -> Answer | None:
        """Tra cứu trực tiếp Danh mục liên hệ công vụ chính thức (`official_contacts.json`) ở System 1."""
        q_low = question.lower()
        contact_cue = re.search(
            r"\b(?:thông tin liên hệ|thông tin liên lạc|liên hệ|liên lạc|email|mail|điện thoại|số máy|sđt|hotline|tổng đài|địa chỉ|website)\b",
            q_low,
        )
        if not contact_cue:
            return None
        # Nếu câu hỏi hỏi về chuyên viên/giảng viên cụ thể hoặc PII cá nhân, để System 2 tra văn bản quy trình & G3 lọc
        if re.search(
            r"\b(?:chuyên viên|giảng viên|cá nhân|di động|riêng|bảo lưu|hoãn thi|chuyển trường|chuyển ngành|thôi học)\b",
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

        # Tách từ khóa nhận diện nhanh viết tắt phổ biến của từng đơn vị
        unit_aliases: list[tuple[str, tuple[str, ...]]] = [
            ("quan ly dao tao", ("qldt", "quan ly dao tao", "tuyen sinh")),
            ("cong tac chinh tri", ("ctsv", "ctctqlsv", "cong tac sinh vien", "quan ly sinh vien", "cong tac chinh tri")),
            ("tien tien", ("aep", "tien tien", "chat luong cao", "pohe")),
            ("dao tao tu xa", ("dttx", "tu xa")),
            ("sau dai hoc", ("sdh", "sau dai hoc", "thac si", "tien si")),
            ("khao thi", ("khao thi", "dam bao chat luong")),
            ("tai chinh", ("tckt", "tai chinh", "ke toan", "hoc phi")),
            ("thanh tra", ("thanh tra", "phap che")),
            ("bo giao duc", ("bo giao duc", "bgddt", "moet", "vu giao duc dai hoc")),
        ]

        best_score = 0.0
        best_contact = None
        for c in contacts:
            u_clean = self._strip_accents(c.unit.lower())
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

            # Khi hỏi khóa cũ (< K63) hoặc so sánh nhiều khóa, chuyển sang System 2 để lọc đúng phiên bản văn bản
            from quycheneu.versioning import detect_cohorts

            cohorts = [cohort] if cohort is not None else detect_cohorts(question)
            if any(c < 63 for c in cohorts) or len(cohorts) > 1:
                return None
            with tracer.span("s1.facts_lookup") as s:
                m = match_fact(question, self.db.all_facts(session_id=session_id))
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
        import unicodedata

        text = text.replace("đ", "d").replace("Đ", "D")
        return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))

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
