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
from quycheneu.guardrails import filter_chunks
from quycheneu.library import detect_semester
from quycheneu.llm.base import Reasoner
from quycheneu.observability import Tracer
from quycheneu.storage import Database
from quycheneu.types import Chunk, Fact, GuardVerdict

_CITE_GROUP = re.compile(r"[\[【](?:(?:nguồn|source)\s*)?(\d+(?:\s*[,;]\s*\d+)*)[\]】]", re.IGNORECASE)
_NUM_TOKEN = re.compile(r"\d+(?:[.,]\d+)?")
_ABSTENTION_PHRASES = (
    "i don't know",
    "don't know based on",
    "không thể xác định",
    "không tìm thấy thông tin",
    "không có thông tin",
    "không đề cập",
    "không đủ căn cứ",
    "không biết",
)
MULTI_QUERY_INTENTS = {"compare", "exam_prep", "connect", "other"}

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


def _is_abstention(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return True
    return any(p in low for p in _ABSTENTION_PHRASES)


def _norm_nums(text: str) -> set[str]:
    out: set[str] = set()
    for n in _NUM_TOKEN.findall(text):
        n_norm = n.replace(",", ".")
        out.add(n_norm if "." in n_norm else (n_norm.lstrip("0") or "0"))
    return out


def cited_refs(text: str, chunks: list[Chunk], *, max_fallback: int = 3) -> list[str]:
    """Return cited source refs `[doc p.X]` from explicit `[1]` tags, or infer the supporting
    retrieved chunks when a small local LLM answers faithfully in prose without `[n]` markers.
    Abstention / IDK answers always return `[]`.
    """
    if not chunks or _is_abstention(text):
        return []

    refs: list[str] = []
    for group in _CITE_GROUP.findall(text):
        for n in re.findall(r"\d+", group):
            i = int(n) - 1
            if 0 <= i < len(chunks) and chunks[i].ref not in refs:
                refs.append(chunks[i].ref)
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
        return [chunks[0].ref]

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
            cohort: int | None = None) -> Draft:
        out = self.graph.invoke({"question": question, "intent": intent, "widen": widen,
                                 "history": history, "session_id": session_id,
                                 "cohort": cohort, "tracer": tracer})
        chunks, text = out["chunks"], out["text"]
        return Draft(text=text, chunks=chunks, citations=cited_refs(text, chunks), verdicts=out["verdicts"])

    # ---- nodes -------------------------------------------------------------------------------
    def _plan(self, s: AgentState) -> AgentState:
        from quycheneu.versioning import detect_cohorts

        question, intent, widen = s["question"], s["intent"], s["widen"]
        with s["tracer"].span("s2.plan") as span:
            # System 1 decides whether planning is worth an LLM call: only multi-part questions need it,
            # and cohort comparisons (e.g. K60 vs K66) already retrieve per-cohort directly in `_act`.
            if intent in MULTI_QUERY_INTENTS and len(detect_cohorts(question)) <= 1:
                queries = self.reasoner.plan_queries(question)
                if question not in queries:
                    queries.append(question)
            else:
                queries = [question]
            span["detail"] = " | ".join(queries)
        search_tool, extra_tools = TOOL_PLANS.get(intent, TOOL_PLANS["other"]) if self.use_tools else ("search", ())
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
        from quycheneu.versioning import detect_cohorts

        pool, filters = dict(s["pool"]), s["filters"]
        scope = _scope(filters)
        tool = s["search_tool"] if filters.get("kind") else "search"
        session_id = s.get("session_id")
        cohort = s.get("cohort")
        q_cohorts = detect_cohorts(s["question"])
        # If the user compares multiple cohorts (e.g. "K60 và K66 khác nhau thế nào?"), retrieve for each cohort!
        if len(q_cohorts) > 1:
            per_k = max(2, s["k"] // len(q_cohorts))
            base_q = s["question"]
            for c_target in q_cohorts:
                c_label = f"{scope}, cohort=K{c_target}"
                with s["tracer"].span(f"s2.tool.{tool}", query=base_q, **filters) as span:
                    hits = self.db.search(base_q, k=per_k, session_id=session_id, cohort=c_target, **filters)
                    span["detail"] = f"'{base_q}' [{c_label}] → {len(hits)} hits"
                for c in hits:
                    pool.setdefault(c.id, c)
            return {"pool": pool}

        for q in s["queries"]:
            c_label = f"{scope}, cohort=K{cohort}" if cohort else scope
            with s["tracer"].span(f"s2.tool.{tool}", query=q, **filters) as span:
                hits = self.db.search(q, k=s["k"], session_id=session_id, cohort=cohort, **filters)
                span["detail"] = f"'{q}' [{c_label}] → {len(hits)} hits"
            for c in hits:
                pool.setdefault(c.id, c)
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
        from quycheneu.versioning import detect_cohorts

        chunks = sorted(s["pool"].values(), key=lambda c: -c.score)[: s["k"] + 2]
        session_id = s.get("session_id")
        cohort = s.get("cohort")
        cohorts = [cohort] if cohort is not None else detect_cohorts(s["question"])
        if "facts_lookup" in s["extra_tools"] and not (any(c < 63 for c in cohorts) or len(cohorts) > 1):
            with s["tracer"].span("s2.tool.facts_lookup") as span:
                facts = top_facts(s["question"], self.db.all_facts(session_id=session_id))
                chunks = [Chunk(id=-100 - i, doc_id=f.doc_id, doc_title=f.doc_title, page=f.page,
                                text=f"{f.attribute}: {f.value}", kind="personal")
                          for i, f in enumerate(facts)] + chunks
                span["detail"] = " | ".join(f"{f.attribute}: {f.value}" for f in facts) or "no matching facts"
        if "get_document" in s["extra_tools"]:
            with s["tracer"].span("s2.tool.get_document") as span:
                doc = best_document(s["question"], self.db.list_documents(session_id=session_id))
                pages = self.db.document_chunks(doc["id"])[:3] if doc else []
                chunks = pages + [c for c in chunks if c.id not in {p.id for p in pages}]
                span["detail"] = f"{doc['title']} ({len(pages)} passages)" if doc else "no matching document"
        if "graph_lookup" in s["extra_tools"]:
            with s["tracer"].span("s2.tool.graph_lookup") as span:
                facts = KnowledgeGraph(self.db).lookup(s["question"])
                graph_chunks = [Chunk(id=-i, doc_id=0, doc_title="knowledge graph", page=0, text=f.text,
                                      label=f"knowledge graph ({', '.join(f.refs[:4])})" if f.refs
                                      else "knowledge graph") for i, f in enumerate(facts, 1)]
                chunks = graph_chunks + chunks
                span["detail"] = f"{len(facts)} fact(s): " + " | ".join(f.text[:80] for f in facts)
        return {"chunks": chunks}

    def _guard(self, s: AgentState) -> AgentState:
        if not self.guard_chunks:
            return {}
        with s["tracer"].span("s1.guard.chunks") as span:
            chunks, verdict = filter_chunks(s["chunks"], self.engine)
            span["detail"] = verdict.detail
        return {"chunks": chunks, "verdicts": [*s["verdicts"], verdict]}

    def _answer(self, s: AgentState) -> AgentState:
        history = s.get("history", "")
        with s["tracer"].span("s2.answer", sources=len(s["chunks"])) as span:
            if history:
                text = self.reasoner.answer(s["question"], s["chunks"], history=history)
            else:
                text = self.reasoner.answer(s["question"], s["chunks"])
            fallback = getattr(self.reasoner, "last_fallback", "")
            span["detail"] = (
                f"{len(s['chunks'])} sources"
                + (" (+memory)" if history else "")
                + (f" [fallback offline: {fallback}]" if fallback else "")
            )
        return {"text": text}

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
