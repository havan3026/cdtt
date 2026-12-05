"""System 2: the slow, deliberate agent, built as a LangGraph state machine.

plan search queries → search (course/semester filters) → if nothing found, broaden and search again →
run the tools System 1 selected → guard retrieved chunks → answer from the sources with citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, StateGraph

from quycheneu.decision.base import DecisionEngine
from quycheneu.decision.facts_match import fact_score, qualifiers_conflict
from quycheneu.decision.text import norm_set, overlap_f1
from quycheneu.graph import KnowledgeGraph
from quycheneu.guardrails import filter_chunks, is_abstention_text, split_answer
from quycheneu.guardrails.pii import email_addresses
from quycheneu.library import detect_semester
from quycheneu.llm.base import Reasoner, get_last_fallback
from quycheneu.observability import Tracer
from quycheneu.storage import Database
from quycheneu.types import Chunk, Fact, GuardVerdict

_CITE_GROUP = re.compile(r"[\[【](?:(?:nguồn|source)\s*)?(\d+(?:\s*[,;]\s*\d+)*)[\]】]", re.IGNORECASE)
_NUM_TOKEN = re.compile(r"\d+(?:[.,]\d+)?")
MULTI_QUERY_INTENTS = {"explain", "compare", "exam_prep", "connect", "other"}
LOCAL_MULTI_QUERY_INTENTS = {"compare", "exam_prep", "connect"}


def _sanitize_planned_queries(question: str, queries: list[str]) -> list[str]:
    """Guard against LLM query rewriters confusing exam-eligibility / midterm-grade questions with 'hoãn thi'."""
    from quycheneu.storage.db import strip_accents

    q_asc = strip_accents(question).lower()
    asks_absence = any(
        k in q_asc
        for k in (
            "hoan thi", "vang thi", "bo thi", "lo thi", "thi bu", "tai nan", "xe tong",
            "dam xe", "gay chan", "gay tay", "om", "benh", "nhap vien", "cap cuu",
            "khong di thi duoc", "khong the di thi", "khong thi duoc", "ly do chinh dang",
        )
    )
    asks_eligibility = any(
        k in q_asc
        for k in (
            "giua ky", "giua ki", "qua trinh", "chuyen can", "diem kem", "diem thap", "cam thi",
            "dieu kien du thi", "dieu kien di thi", "co duoc di thi", "co duoc du thi",
            "duoc di thi khong", "duoc du thi khong",
        )
    )
    if asks_eligibility and not asks_absence:
        filtered = [
            q for q in queries
            if not any(bad in strip_accents(q).lower() for bad in ("hoan thi", "thi bo sung", "thi bu"))
        ]
        return filtered
    return queries

# System 1 chooses the tools from the intent (no LLM tool-calling: cheaper and predictable on small
# local models). "search" scopes: library_search = study material, vault_search = personal documents,
# search = everything. A scope that finds nothing is broadened to all documents.
TOOL_PLANS: dict[str, tuple[str, tuple[str, ...]]] = {
    "fact_lookup": ("vault_search", ("facts_lookup",)),
    "fetch_doc": ("vault_search", ("get_document",)),
    "explain": ("library_search", ()),
    "compare": ("library_search", ()),
    "exam_prep": ("library_search", ()),
    "connect": ("library_search", ("graph_lookup",)),
    "other": ("search", ()),
}
SEARCH_KIND = {"library_search": "library", "vault_search": "personal", "search": None}


@dataclass
class Draft:
    text: str
    chunks: list[Chunk]
    citations: list[str]
    verdicts: list[GuardVerdict] = field(default_factory=list)
    streamed: bool = False


class _GuardedSentenceStreamer:
    """Buffer streamed LLM deltas until sentence boundaries, emitting only grounded & PII-redacted sentences.

    Restores live progressive streaming (low TTFT) even when guardrails are enabled, while guaranteeing
    that ungrounded hallucinations, unverified emails, and private PII never leak into SSE token events.
    """

    def __init__(self, on_token, sources: list[Chunk], grounder, threshold: float):
        from quycheneu.decision.grounding import Grounder

        self.on_token = on_token
        self.sources = sources
        self.threshold = threshold
        self.fast_grounder = (
            grounder
            if getattr(grounder, "rule", "lexical") == "lexical"
            else Grounder(rule="lexical", thresholds={"lexical": threshold})
        )
        self._buf = ""
        self.emitted = 0

    def _try_emit(self, sentence: str) -> None:
        from quycheneu.guardrails import IDK, ground_answer
        from quycheneu.guardrails.pii import redact

        sent = sentence.strip()
        if not sent:
            return
        g = ground_answer(sent, self.sources, self.fast_grounder, policy="trim", threshold=self.threshold)
        if not g.verdict.passed or not g.text.strip() or g.text.strip() == IDK:
            return
        safe = redact(g.text.strip())
        if not safe:
            return
        prefix = " " if self.emitted > 0 else ""
        self.emitted += 1
        self.on_token(prefix + safe)

    def push(self, delta: str) -> None:
        from quycheneu.decision.grounding import sentence_spans

        if not delta:
            return
        self._buf += delta
        spans = sentence_spans(self._buf)
        if len(spans) >= 2:
            for completed in spans[:-1]:
                self._try_emit(completed)
            self._buf = spans[-1]

    def flush(self) -> None:
        if self._buf.strip():
            self._try_emit(self._buf)
            self._buf = ""


def detect_course(question: str, courses: list[str]) -> str | None:
    q = question.lower()
    for course in courses:
        if re.search(rf"\b{re.escape(course.lower())}\b", q):
            return course
    return None


def top_facts(question: str, facts: list[Fact], n: int = 3, min_score: float = 0.30) -> list[Fact]:
    """Facts strongly related to the question (excluding conflicting domains/ranks), as evidence for System 2."""
    q = norm_set(question, drop_generic=True)
    scored = [
        (fact_score(q, f.attribute), 1 if f.validity_status == "active" else 0, f)
        for f in facts
        if not qualifiers_conflict(question, f.attribute)
    ]
    out: list[Fact] = []
    seen_attrs: set[str] = set()
    for score, _, f in sorted(scored, key=lambda x: (-x[0], -x[1])):
        if score < min_score:
            break
        if f.attribute in seen_attrs:
            continue
        seen_attrs.add(f.attribute)
        out.append(f)
        if len(out) >= n:
            break
    return out


def best_document(question: str, documents) -> dict | None:
    q = norm_set(question, drop_generic=True)
    scored = sorted(((overlap_f1(q, norm_set(f"{d['title']} {d['doc_type']}".replace("_", " "))), d)
                     for d in documents), key=lambda x: -x[0])
    return scored[0][1] if scored and scored[0][0] > 0 else None


def _scope(filters: dict) -> str:
    return ", ".join(f"{name}={value}" for name, value in filters.items()) or "all documents"


def _norm_nums(text: str) -> set[str]:
    out: set[str] = set()
    for n in _NUM_TOKEN.findall(text):
        n_norm = n.replace(",", ".")
        out.add(n_norm if "." in n_norm else (n_norm.lstrip("0") or "0"))
    return out


def _bigrams(text: str) -> set[tuple[str, str]]:
    from quycheneu.storage.db import content_tokens_ascii

    toks = content_tokens_ascii(text)
    return set(zip(toks, toks[1:])) if len(toks) >= 2 else set()


def _chunk_support_score(claim: str, ch: Chunk) -> float:
    """Measure how strongly chunk `ch` supports `claim` (content words + Vietnamese bigrams + numbers)."""
    from quycheneu.storage.db import strip_accents

    claim_toks = norm_set(claim, drop_generic=True)
    claim_asc = norm_set(strip_accents(claim), drop_generic=True)
    if not claim_toks and not claim_asc:
        return 0.0
    ch_toks = norm_set(ch.text, drop_generic=True) | norm_set(ch.doc_title.replace("_", " "), drop_generic=True)
    ch_asc = norm_set(strip_accents(ch.text), drop_generic=True) | norm_set(
        strip_accents(ch.doc_title.replace("_", " ")), drop_generic=True
    )
    cov = len(claim_toks & ch_toks) / max(1, len(claim_toks))
    cov_asc = len(claim_asc & ch_asc) / max(1, len(claim_asc))
    word_cov = max(cov, cov_asc)

    c_bi = _bigrams(claim)
    bi_cov = (len(c_bi & _bigrams(ch.text)) / len(c_bi)) if c_bi else word_cov

    c_nums = _norm_nums(claim)
    ch_nums = _norm_nums(f"{ch.doc_title} {ch.text}")
    if c_nums:
        num_cov = len(c_nums & ch_nums) / len(c_nums)
        score = 0.50 * word_cov + 0.25 * bi_cov + 0.25 * num_cov
    else:
        score = 0.65 * word_cov + 0.35 * bi_cov

    sig_nums = {n for n in c_nums if len(n) >= 2 and "." not in n}
    title_nums = {n for n in _norm_nums(ch.doc_title) if len(n) >= 2}
    if sig_nums & title_nums:
        score += 0.15
    return score


def cited_refs(text: str, chunks: list[Chunk], *, max_fallback: int = 3) -> list[str]:
    """Return cited source refs `[doc p.X]` from explicit `[1]` tags, verifying that each tag
    actually points to the chunk supporting its sentence (correcting small-LLM index mix-ups
    like tagging a `[2]` p.13 fact with `[1]` p.12), or infer supporting chunks if tags were omitted.
    Abstention / IDK answers always return `[]`.
    """
    if not chunks or is_abstention_text(text):
        return []

    refs: list[str] = []
    sentences = split_answer(text)
    for sent in sentences:
        emails = email_addresses(sent)
        if emails:
            # Cite the passage containing the exact address, even if the model omitted its tag.
            for email in sorted(emails):
                matching = [ch for ch in chunks if email in email_addresses(ch.text)]
                if matching:
                    ref = max(matching, key=lambda ch: _chunk_support_score(sent, ch)).ref
                    if ref not in refs:
                        refs.append(ref)
            continue
        groups = _CITE_GROUP.findall(sent)
        if not groups:
            continue
        claim = _CITE_GROUP.sub("", sent).strip()
        # Use full answer when the tagged sentence itself is too short to evaluate reliably
        eval_text = claim if len(norm_set(claim, drop_generic=True)) >= 3 else _CITE_GROUP.sub("", text).strip()
        indices: list[int] = []
        for group in groups:
            for n in re.findall(r"\d+", group):
                idx = int(n) - 1
                if 0 <= idx < len(chunks) and idx not in indices:
                    indices.append(idx)
        if not indices:
            continue

        # Repair small-LLM citation index misattribution (only when cited chunk is weak & another chunk strongly dominates)
        if len(indices) == 1 and len(chunks) > 1:
            idx = indices[0]
            scores = [_chunk_support_score(eval_text, ch) for ch in chunks]
            cited_sc = scores[idx]
            best_idx = max(range(len(chunks)), key=lambda i: (scores[i], -i))
            if best_idx != idx and cited_sc < 0.65 and scores[best_idx] >= max(0.42, cited_sc + 0.18):
                idx = best_idx
            if chunks[idx].ref not in refs:
                refs.append(chunks[idx].ref)
        else:
            for idx in indices:
                if chunks[idx].ref not in refs:
                    refs.append(chunks[idx].ref)

    if refs:
        return refs

    # Fallback: small local LLMs (e.g. qwen2.5:3b) often omit `[1]` or cite prose like
    # "(Quy chế 110, Điều 8)". Match the grounded answer against the retrieved chunks so
    # students always see the exact source document and page number.
    ans_toks = norm_set(text, drop_generic=True)
    ans_nums = _norm_nums(text)
    scored: list[tuple[float, int, Chunk]] = []
    for idx, ch in enumerate(chunks):
        ch_toks = norm_set(ch.text, drop_generic=True)
        title_toks = norm_set(ch.doc_title.replace("_", " "), drop_generic=True)
        all_ch_toks = ch_toks | title_toks
        overlap = len(ans_toks & all_ch_toks)
        cov = overlap / max(1, len(ans_toks))
        ch_nums = _norm_nums(f"{ch.doc_title} {ch.text}")
        # Significant numbers (decimals or >= 2 digits, e.g. 3.20, 3.59, 110, 712, 15) strongly anchor the source
        sig_nums = {n for n in ans_nums if "." in n or len(n) >= 2}
        num_hits = len(sig_nums & ch_nums)
        # Doc number mentioned in answer matching chunk title (e.g. "Quy chế 110" -> QD_110)
        title_nums = {n for n in _norm_nums(ch.doc_title) if len(n) >= 2}
        title_num_hits = len(sig_nums & title_nums)
        score = cov + 0.12 * num_hits + 0.35 * title_num_hits
        if overlap > 0 or num_hits > 0 or title_num_hits > 0:
            scored.append((score, -idx, ch))

    if not scored:
        return []

    scored.sort(key=lambda x: (-x[0], -x[1]))
    best_score = scored[0][0]
    cutoff = best_score * 0.55
    for score, _, ch in scored:
        if score < cutoff and refs:
            break
        if ch.ref not in refs:
            refs.append(ch.ref)
            if len(refs) >= max_fallback:
                break
    return refs


class AgentState(TypedDict, total=False):
    """Everything the System-2 graph passes between nodes for one question."""

    question: str
    intent: str
    widen: bool
    history: str
    session_id: str | None
    cohort: int | None
    on_token: object
    stream_grounder: object
    stream_threshold: float
    skip_if_top_ids: tuple[int, ...] | None
    retry_from: list[Chunk] | None
    extra_chunks: list[Chunk] | None
    tracer: Tracer
    search_tool: str
    extra_tools: tuple[str, ...]
    queries: list[str]
    filters: dict
    step: int
    k: int
    pool: dict[int, Chunk]
    chunks: list[Chunk]
    verdicts: list[GuardVerdict]
    text: str
    streamed: bool


class System2Agent:
    """System 2 as a LangGraph state machine:

        plan → act ─(nothing found in scope)→ broaden → act
                  └─(found / out of steps)──→ tools → guard → answer → END

    `plan` (LLM, multi-part questions only) writes search queries; `act` searches with course and
    semester filters; `broaden` drops the filters; `tools` runs the extra tools the System-1 intent
    calls for (e.g. graph_lookup for 'connect'); `guard` strips injected text; `answer` (LLM)
    writes a cited answer. Every node is a traced span.
    """

    def __init__(self, db: Database, reasoner: Reasoner, engine: DecisionEngine, *, top_k: int = 5,
                 max_steps: int = 2, guard_chunks: bool = True, use_tools: bool = True):
        self.db, self.reasoner, self.engine = db, reasoner, engine
        self.top_k, self.max_steps, self.guard_chunks = top_k, max_steps, guard_chunks
        self.use_tools = use_tools  # False = only search (+ graph for 'connect'), search only
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        for name, fn in [("plan", self._plan), ("act", self._act), ("broaden", self._broaden),
                         ("tools", self._tools), ("guard", self._guard), ("answer", self._answer)]:
            g.add_node(name, fn)
        g.set_entry_point("plan")
        g.add_edge("plan", "act")
        g.add_conditional_edges("act", self._decide, {"broaden": "broaden", "continue": "tools"})
        g.add_edge("broaden", "act")
        g.add_edge("tools", "guard")
        g.add_edge("guard", "answer")
        g.add_edge("answer", END)
        return g.compile()

    def run(self, question: str, tracer: Tracer, *, intent: str = "other", widen: bool = False,
            history: str = "", session_id: str | None = None,
            cohort: int | None = None, on_token=None,
            stream_grounder=None, stream_threshold: float = 0.5,
            skip_if_top_ids: tuple[int, ...] | None = None,
            retry_from: list[Chunk] | None = None,
            extra_chunks: list[Chunk] | None = None) -> Draft:
        out = self.graph.invoke({"question": question, "intent": intent, "widen": widen,
                                 "history": history, "session_id": session_id,
                                 "cohort": cohort, "on_token": on_token,
                                 "stream_grounder": stream_grounder,
                                 "stream_threshold": stream_threshold,
                                 "skip_if_top_ids": skip_if_top_ids,
                                 "retry_from": retry_from,
                                 "extra_chunks": extra_chunks,
                                 "tracer": tracer})
        chunks, text = out["chunks"], out["text"]
        return Draft(text=text, chunks=chunks, citations=cited_refs(text, chunks),
                     verdicts=out["verdicts"], streamed=bool(out.get("streamed", False)))

    # ---- nodes -------------------------------------------------------------------------------
    def _plan(self, s: AgentState) -> AgentState:
        from quycheneu.versioning import detect_cohorts, detect_document_numbers

        question, intent, widen = s["question"], s["intent"], s["widen"]
        with s["tracer"].span("s2.plan") as span:
            # System 1 decides whether planning is worth an LLM call:
            # - Never waste an extra `plan_queries` LLM call during `s2.retry` (`widen=True`).
            # - Cohort comparisons (e.g. K60 vs K66) already retrieve per-cohort directly in `_act`.
            # - For local Ollama small models (e.g. 3B on CPU), only plan genuinely multi-part intents
            #   (compare/exam_prep/connect) to cut latency in half and avoid 3B query hallucination on single-topic explain.
            allowed_intents = (
                LOCAL_MULTI_QUERY_INTENTS
                if getattr(self.reasoner, "name", "") == "ollama"
                else MULTI_QUERY_INTENTS
            )
            if (not widen and intent in allowed_intents and len(detect_cohorts(question)) <= 1
                    and len(detect_document_numbers(question)) <= 1):
                queries = _sanitize_planned_queries(question, self.reasoner.plan_queries(question))
                if question not in queries:
                    queries.append(question)
            else:
                queries = [question]
            span["detail"] = " | ".join(queries)
        search_tool, extra_tools = TOOL_PLANS.get(intent, TOOL_PLANS["other"]) if self.use_tools else ("search", ())
        if search_tool == "vault_search" and not widen and not self.db.has_personal_docs(s.get("session_id")):
            search_tool = "search"
        # personal documents have no course, so the vault search scopes by semester only
        course = None if search_tool == "vault_search" else detect_course(question, self.db.courses())
        filters = {} if widen else {"course": course, "semester": detect_semester(question),
                                    "kind": SEARCH_KIND[search_tool]}
        if intent == "connect" and not self.use_tools:
            extra_tools = ("graph_lookup",)
        return {"queries": queries, "filters": {k: v for k, v in filters.items() if v is not None},
                "search_tool": search_tool if filters.get("kind") else "search", "extra_tools": extra_tools,
                "step": 1, "k": self.top_k * (2 if widen else 1), "pool": {}, "verdicts": []}

    def _act(self, s: AgentState) -> AgentState:
        from quycheneu.versioning import detect_cohorts, detect_document_numbers

        pool, filters = dict(s["pool"]), s["filters"]
        scope = _scope(filters)
        tool = s["search_tool"] if filters.get("kind") else "search"
        session_id = s.get("session_id")
        cohort = s.get("cohort")
        q_cohorts = detect_cohorts(s["question"])
        doc_numbers = detect_document_numbers(s["question"])
        if len(doc_numbers) > 1:
            per_document = []
            doc_filters = {name: value for name, value in filters.items() if name != "kind"}
            for number in doc_numbers:
                with s["tracer"].span("s2.tool.search", doc_number=number) as span:
                    hits = self.db.search(s["question"], k=max(2, s["k"] // len(doc_numbers)),
                                          doc_number=number, kind="library", session_id=session_id,
                                          **doc_filters)
                    span["detail"] = f"Văn bản {number}: {len(hits)} đoạn"
                    per_document.append(hits)
            # Interleave so a longer or higher-scoring document cannot consume the prompt alone.
            for position in range(max((len(hits) for hits in per_document), default=0)):
                for hits in per_document:
                    if position < len(hits):
                        chunk = hits[position]
                        pool.setdefault(chunk.id, chunk)
            return {"pool": pool}
        # If the user compares multiple cohorts (e.g. "K60 và K66 khác nhau thế nào?"), retrieve for each cohort!
        if len(q_cohorts) > 1:
            per_k = max(2, s["k"] // len(q_cohorts))
            base_q = s["question"]
            per_cohort = []
            for c_target in q_cohorts:
                c_label = f"{scope}, cohort=K{c_target}"
                with s["tracer"].span(f"s2.tool.{tool}", query=base_q, **filters) as span:
                    hits = self.db.search(base_q, k=per_k, session_id=session_id, cohort=c_target, **filters)
                    if not doc_numbers:
                        # Prefer cohort-bound regulation hits (including cross-referenced clauses like Điều 14)
                        # and backfill any remaining slots with general search results.
                        scoped = self.db.search(base_q, k=per_k, session_id=session_id, cohort=c_target,
                                                cohort_scoped=True, **filters)
                        if scoped:
                            scoped_ids = {chunk.id for chunk in scoped}
                            hits = (scoped + [chunk for chunk in hits if chunk.id not in scoped_ids])[:per_k]
                    span["detail"] = f"'{base_q}' [{c_label}] → {len(hits)} hits"
                per_cohort.append(hits)
            for position in range(max(map(len, per_cohort))):
                for hits in per_cohort:
                    if position < len(hits):
                        chunk = hits[position]
                        pool.setdefault(chunk.id, chunk)
            return {"pool": pool}

        hit_counts: dict[int, int] = {}
        for q in s["queries"]:
            c_label = f"{scope}, cohort=K{cohort}" if cohort else scope
            with s["tracer"].span(f"s2.tool.{tool}", query=q, **filters) as span:
                hits = self.db.search(q, k=s["k"], session_id=session_id, cohort=cohort, **filters)
                span["detail"] = f"'{q}' [{c_label}] → {len(hits)} hits"
            for c in hits:
                hit_counts[c.id] = hit_counts.get(c.id, 0) + 1
                if c.id not in pool or c.score > pool[c.id].score:
                    pool[c.id] = c
        # Reward chunks independently confirmed by multiple rewritten queries (without mutating cached objects)
        for cid, count in hit_counts.items():
            if count > 1 and cid in pool:
                ch = pool[cid]
                pool[cid] = Chunk(
                    id=ch.id, doc_id=ch.doc_id, doc_title=ch.doc_title, page=ch.page,
                    text=ch.text, course=ch.course, kind=ch.kind,
                    score=ch.score + min(2, count - 1) * 8.0, topic=ch.topic, label=ch.label,
                )
        return {"pool": pool}

    def _decide(self, s: AgentState) -> str:
        if s["pool"] or not s["filters"] or s["step"] >= self.max_steps:
            return "continue"
        return "broaden"

    def _broaden(self, s: AgentState) -> AgentState:
        with s["tracer"].span("s2.replan") as span:
            span["detail"] = f"step {s['step']}: no results in [{_scope(s['filters'])}], searching all documents"
        return {"filters": {}, "step": s["step"] + 1}

    def _tools(self, s: AgentState) -> AgentState:
        from quycheneu.versioning import QD_712_FIRST_COHORT, detect_cohorts, detect_document_numbers

        numbers = detect_document_numbers(s["question"])
        compare_docs = len(numbers) > 1
        candidates = list(s["pool"].values())
        session_id = s.get("session_id")
        cohort = s.get("cohort")
        cohorts = detect_cohorts(s["question"]) or ([cohort] if cohort is not None else [])
        chunks = (candidates if compare_docs or len(cohorts) > 1
                  else sorted(candidates, key=lambda c: -c.score))[: s["k"] + 2]
        if ("facts_lookup" in s["extra_tools"] and not numbers
                and not (any(c < QD_712_FIRST_COHORT for c in cohorts) or len(cohorts) > 1)):
            with s["tracer"].span("s2.tool.facts_lookup") as span:
                active_facts = [f for f in self.db.all_facts(session_id=session_id) if f.validity_status == "active"]
                facts = top_facts(s["question"], active_facts, n=2, min_score=0.50)
                chunks = [Chunk(id=-100 - i, doc_id=f.doc_id, doc_title=f.doc_title, page=f.page,
                                text=f"{f.attribute}: {f.value}", kind="personal")
                          for i, f in enumerate(facts)] + chunks
                span["detail"] = " | ".join(f"{f.attribute}: {f.value}" for f in facts) or "no matching facts"
        if "get_document" in s["extra_tools"] and not compare_docs:
            with s["tracer"].span("s2.tool.get_document") as span:
                doc = best_document(s["question"], self.db.list_documents(session_id=session_id))
                pages = self.db.document_chunks(doc["id"])[:3] if doc else []
                chunks = pages + [c for c in chunks if c.id not in {p.id for p in pages}]
                span["detail"] = f"{doc['title']} ({len(pages)} passages)" if doc else "no matching document"
        if "graph_lookup" in s["extra_tools"] and not compare_docs:
            with s["tracer"].span("s2.tool.graph_lookup") as span:
                facts = KnowledgeGraph(self.db).lookup(s["question"])
                graph_chunks = [Chunk(id=-i, doc_id=0, doc_title="knowledge graph", page=0, text=f.text,
                                      label=f"knowledge graph ({', '.join(f.refs[:4])})" if f.refs
                                      else "knowledge graph") for i, f in enumerate(facts, 1)]
                chunks = graph_chunks + chunks
                span["detail"] = f"{len(facts)} fact(s): " + " | ".join(f.text[:80] for f in facts)
        if s.get("extra_chunks"):
            chunks = list(s["extra_chunks"]) + chunks
        return {"chunks": chunks}

    def _guard(self, s: AgentState) -> AgentState:
        if not self.guard_chunks:
            return {}
        with s["tracer"].span("s1.guard.chunks") as span:
            chunks, verdict = filter_chunks(s["chunks"], self.engine)
            span["detail"] = verdict.detail
        return {"chunks": chunks, "verdicts": [*s["verdicts"], verdict]}

    def _answer(self, s: AgentState) -> AgentState:
        from quycheneu.guardrails import IDK
        from quycheneu.storage.db import content_tokens_ascii

        history = s.get("history", "")
        on_token = s.get("on_token")
        stream_grounder = s.get("stream_grounder")
        stream_threshold = float(s.get("stream_threshold", 0.5))
        skip_ids = s.get("skip_if_top_ids")
        source_view = getattr(self.reasoner, "answer_sources", None)
        sources = source_view(s["question"], s["chunks"]) if source_view else s["chunks"]
        streamer = (
            _GuardedSentenceStreamer(on_token, sources, stream_grounder, stream_threshold)
            if (on_token is not None and stream_grounder is not None and sources)
            else None
        )
        eff_on_token = streamer.push if streamer is not None else on_token
        with s["tracer"].span("s2.answer", sources=len(sources)) as span:
            if skip_ids is not None:
                doc_ids = tuple(c.id for c in s["chunks"] if c.id > -100)[: len(skip_ids)]
                if doc_ids and doc_ids == skip_ids:
                    span["detail"] = "skipped redundant LLM call (same top sources)"
                    return {"text": IDK, "chunks": sources, "streamed": False}
            if (previous := s.get("retry_from")) is not None:
                previous_text = {(chunk.id, chunk.text) for chunk in previous}
                terms = set(content_tokens_ascii(s["question"]))
                if len(terms) < 2 or not any(
                    chunk.id > 0 and (chunk.id, chunk.text) not in previous_text
                    and len(terms.intersection(content_tokens_ascii(chunk.text))) >= min(3, len(terms))
                    for chunk in sources
                ):
                    span["detail"] = "skipped retry (no new relevant excerpt in the answer prompt)"
                    return {"text": IDK, "chunks": sources, "streamed": False}
            kwargs: dict = {}
            if history:
                kwargs["history"] = history
            if eff_on_token is not None:
                kwargs["on_token"] = eff_on_token
            if source_view is not None:
                kwargs["prepared"] = True
            try:
                text = self.reasoner.answer(s["question"], sources, **kwargs)
            except TypeError:
                kwargs.pop("prepared", None)
                try:
                    text = self.reasoner.answer(s["question"], sources, **kwargs)
                except TypeError:
                    # Backward compatibility for custom/mock reasoners that don't accept `on_token`
                    kwargs.pop("on_token", None)
                    text = self.reasoner.answer(s["question"], sources, **kwargs)
            if streamer is not None:
                streamer.flush()
            fallback = get_last_fallback(self.reasoner)
            span["detail"] = (
                f"{len(sources)} sources"
                + (" (+memory)" if history else "")
                + (f" [fallback offline: {fallback}]" if fallback else "")
            )
        streamed = (streamer.emitted > 0) if streamer is not None else (on_token is not None)
        return {"text": text, "chunks": sources, "streamed": streamed}

    def plain_rag(self, question: str, tracer: Tracer, *, history: str = "",
                  session_id: str | None = None) -> Draft:
        """Baseline B1: retrieve once, answer once. No planning, no guards."""
        with tracer.span("plain.search") as s:
            chunks = self.db.search(question, k=self.top_k, session_id=session_id)
            s["detail"] = f"{len(chunks)} hits"
        with tracer.span("plain.answer"):
            text = (self.reasoner.answer(question, chunks, history=history)
                    if history else self.reasoner.answer(question, chunks))
        return Draft(text=text, chunks=chunks, citations=cited_refs(text, chunks))
