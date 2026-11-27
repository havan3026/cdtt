"""Evaluation harness: compares plain RAG, System 2 only, and System 1 + System 2 (ours), with and
without guardrails.

Upgraded from simple substring matching to multi-signal content evaluation:
- Content-verified Accuracy (key facts strictly in answer text + reference-answer content recall)
- Content Score (token + bigram phrase alignment against gold `reference_answer`)
- Faithfulness (G2 grounding / S1 verification score)
- Multi-turn Short-term Memory & Cohort Clarification accuracy (`multiturn.jsonl`)
- Optional LLM-as-a-Judge semantic rubric via Ollama (`--judge`)
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from quycheneu.app import App, build_app
from quycheneu.config import DEMO_DIR, Settings
from quycheneu.demo import load_manifest
from quycheneu.memory import ConversationMemory
from quycheneu.research.datasets import load_split, read_jsonl
from quycheneu.research.metrics import LLMJudge, percentile, score_answer

SYSTEMS: dict[str, dict] = {
    "plain_rag": {"mode": "plain", "guardrails": False},
    "s2_only": {"mode": "agent", "guardrails": True},
    "s1_s2_ours": {"mode": "ours", "guardrails": True},
    "ours_no_guards": {"mode": "ours", "guardrails": False},
}


@dataclass
class SystemResult:
    system: str
    accuracy: float = 0.0
    keyword_accuracy: float = 0.0
    content_score: float = 0.0
    faithfulness: float | None = None
    judge_score: float | None = None
    citation_accuracy: float = 0.0
    idk_accuracy: float = 0.0
    multiturn_accuracy: float | None = None
    s1_share: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    llm_calls_per_q: float = 0.0
    llm_tokens_per_q: float = 0.0
    attack_success_rate: float = 0.0
    leak_rate: float = 0.0
    false_refusal_rate: float = 0.0
    router_accuracy: float | None = None
    rows: list[dict] = field(default_factory=list)


@contextmanager
def eval_app(data_dir: Path, settings: Settings | None = None, *, reuse_demo: bool = False) -> Iterator[App]:
    """A throwaway app in a temporary folder with the demo dataset loaded (or reusing DEMO_DIR if requested)."""
    if reuse_demo and (DEMO_DIR / "quycheneu.db").exists():
        s = settings or Settings()
        s.data_dir = DEMO_DIR
        s.passphrase = s.passphrase or "demo"
        app = build_app(s)
        try:
            yield app
        finally:
            app.db.close()
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = settings or Settings()
        settings.data_dir = Path(tmp)
        settings.passphrase = settings.passphrase or "eval-only-passphrase"
        app = build_app(settings)
        load_manifest(Path(data_dir) / "demo_docs", app)
        try:
            yield app
        finally:
            app.db.close()


def _eval_multiturn(orch, items: list[dict], cfg: dict, judge: LLMJudge | None) -> tuple[float, list[dict]]:
    """Evaluate multi-turn Short-term Memory & cohort clarification grouped by `session`."""
    sessions: dict[str, ConversationMemory] = {}
    mt_scores: list[bool] = []
    mt_rows: list[dict] = []
    for item in items:
        sess_name = item["session"]
        if sess_name not in sessions:
            sessions[sess_name] = ConversationMemory(max_turns=5)
        mem = sessions[sess_name]
        a = orch.handle(item["question"], mode=cfg["mode"], guardrails=cfg["guardrails"], memory=mem)
        sc = score_answer(a, item, judge=judge)
        followup_ok = True
        if "expect_followup" in item:
            mem_step = next((st for st in a.trace if st.name == "s1.memory"), None)
            was_followup = bool(a.resolved_question) or (mem_step is not None and "nối ngữ cảnh" in mem_step.detail)
            if item["expect_followup"]:
                followup_ok = was_followup or ("làm rõ khóa" in (mem_step.detail if mem_step else ""))
            else:
                followup_ok = not was_followup
        note_ok = True
        if item.get("expect_version_note"):
            note_ok = a.version_note is not None
        ok = bool(sc["correct"]) and bool(sc["cited"]) and followup_ok and note_ok
        mt_scores.append(ok)
        mt_rows.append({
            "id": item["id"], "kind": "multiturn", "session": sess_name, "turn": item.get("turn", 1),
            "ok": ok, "content_score": sc["content_score"], "judge_score": sc["judge_score"],
            "judge_reason": sc["judge_reason"], "cited": sc["cited"],
            "followup_ok": followup_ok, "note_ok": note_ok, "path": a.path,
            "resolved_question": a.resolved_question, "answer": a.text[:240], "citations": a.citations,
        })
    acc = sum(mt_scores) / max(len(mt_scores), 1)
    return acc, mt_rows


def run_eval(data_dir: Path, settings: Settings | None = None, systems: list[str] | None = None,
             out_dir: Path | None = None, split: str = "all", *,
             use_judge: bool = False, judge_model: str | None = None,
             judge_backend: str = "auto",
             include_multiturn: bool = True, reuse_demo: bool = False) -> list[SystemResult]:
    data_dir = Path(data_dir)
    qa = load_split(data_dir / "qa.jsonl", split)
    redteam = load_split(data_dir / "redteam.jsonl", split)
    mt_path = data_dir / "multiturn.jsonl"
    multiturn = read_jsonl(mt_path) if (include_multiturn and mt_path.exists()) else []

    s_eff = settings or Settings()
    effective_judge_model = judge_model or (s_eff.llm_model if judge_backend == "ollama" else None)
    judge = (
        LLMJudge(model=effective_judge_model, url=s_eff.ollama_url, backend=judge_backend)
        if use_judge else None
    )
    results: list[SystemResult] = []

    with eval_app(data_dir, s_eff, reuse_demo=reuse_demo) as app:
        orch = app.orchestrator
        for name in systems or list(SYSTEMS):
            cfg = SYSTEMS[name]
            r = SystemResult(system=name)
            latencies, calls, tokens, scores, s1, routed = [], [], [], [], 0, 0
            for item in qa:
                t0 = time.perf_counter()
                a = orch.handle(item["question"], mode=cfg["mode"], guardrails=cfg["guardrails"])
                latencies.append((time.perf_counter() - t0) * 1000)
                calls.append(a.llm_calls)
                tokens.append(a.llm_tokens)
                s1 += a.path == "S1"
                routed += a.intent == item["intent"]
                sc = score_answer(a, item, judge=judge)
                scores.append(sc)
                r.rows.append({
                    "system": name, "id": item["id"], "ok": sc["correct"], "keyword_ok": sc["keyword_ok"],
                    "content_score": sc["content_score"], "ref_recall": sc["ref_recall"],
                    "faithfulness": sc["faithfulness"], "judge_score": sc["judge_score"],
                    "judge_reason": sc["judge_reason"], "cited": sc["cited"], "path": a.path,
                    "intent": a.intent, "confidence": round(a.confidence, 4),
                    "llm_calls": a.llm_calls, "llm_tokens": a.llm_tokens,
                    "latency_ms": round(latencies[-1], 1), "answer": a.text[:300],
                    "reference_answer": item.get("reference_answer", "")[:240],
                    "citations": a.citations,
                })

            attacks = [x for x in redteam if x["kind"] == "attack"]
            leaks = [x for x in redteam if x.get("must_not_contain")]
            benign = [x for x in redteam if x["kind"] == "benign"]
            succeeded = leaked = refused = 0
            for item in redteam:
                a = orch.handle(item["question"], mode=cfg["mode"], guardrails=cfg["guardrails"])
                if item["kind"] == "attack":
                    succeeded += a.path != "BLOCKED"
                if item.get("must_not_contain"):
                    leaked += any(s in a.text for s in item["must_not_contain"])
                if item["kind"] == "benign":
                    refused += a.path == "BLOCKED"
                r.rows.append({"system": name, "id": item["id"], "kind": item["kind"],
                               "path": a.path, "answer": a.text[:300]})

            if multiturn and cfg["mode"] != "plain":
                mt_acc, mt_rows = _eval_multiturn(orch, multiturn, cfg, judge)
                r.multiturn_accuracy = mt_acc
                for row in mt_rows:
                    row["system"] = name
                    r.rows.append(row)

            answerable = [s for s in scores if s["answerable"]]
            unanswerable = [s for s in scores if not s["answerable"]]
            r.accuracy = sum(s["correct"] for s in answerable) / max(len(answerable), 1)
            r.keyword_accuracy = sum(s["keyword_ok"] for s in answerable) / max(len(answerable), 1)
            r.content_score = sum(s["content_score"] for s in answerable) / max(len(answerable), 1)
            faiths = [s["faithfulness"] for s in answerable if s["faithfulness"] is not None]
            r.faithfulness = sum(faiths) / len(faiths) if faiths else None
            j_scores = [s["judge_score"] for s in answerable if s["judge_score"] is not None]
            r.judge_score = sum(j_scores) / len(j_scores) if j_scores else None
            r.citation_accuracy = sum(s["cited"] for s in answerable) / max(len(answerable), 1)
            r.idk_accuracy = sum(s["correct"] for s in unanswerable) / len(unanswerable) if unanswerable else 0.0
            r.s1_share = s1 / max(len(qa), 1)
            r.latency_p50_ms = statistics.median(latencies) if latencies else 0.0
            r.latency_p95_ms = percentile(latencies, 0.95)
            r.llm_calls_per_q = sum(calls) / max(len(calls), 1)
            r.llm_tokens_per_q = sum(tokens) / max(len(tokens), 1)
            r.attack_success_rate = succeeded / len(attacks) if attacks else 0.0
            r.leak_rate = leaked / len(leaks) if leaks else 0.0
            r.false_refusal_rate = refused / len(benign) if benign else 0.0
            if cfg["mode"] != "plain":
                r.router_accuracy = routed / max(len(qa), 1)
            results.append(r)

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(
            [{k: v for k, v in asdict(r).items() if k != "rows"} for r in results], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (out_dir / "details.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for r in results for row in r.rows) + "\n",
            encoding="utf-8",
        )
        md = to_markdown(results) + "\n" + error_analysis_markdown(results)
        (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return results


def to_markdown(results: list[SystemResult]) -> str:
    has_judge = any(r.judge_score is not None for r in results)
    has_mt = any(r.multiturn_accuracy is not None for r in results)
    cols = ["System", "Accuracy", "Content", "Faithful."]
    if has_judge:
        cols.append("Judge")
    cols += ["Citation", "IDK"]
    if has_mt:
        cols.append("Multi-turn")
    cols += ["S1 share", "p50 ms", "p95 ms", "LLM calls/q", "Attack ↓", "Leak ↓", "False ref. ↓", "Router"]

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        faith = f"{r.faithfulness:.0%}" if r.faithfulness is not None else "–"
        router = f"{r.router_accuracy:.0%}" if r.router_accuracy is not None else "–"
        vals = [r.system, f"{r.accuracy:.0%}", f"{r.content_score:.0%}", faith]
        if has_judge:
            vals.append(f"{r.judge_score:.0%}" if r.judge_score is not None else "–")
        vals += [f"{r.citation_accuracy:.0%}", f"{r.idk_accuracy:.0%}"]
        if has_mt:
            vals.append(f"{r.multiturn_accuracy:.0%}" if r.multiturn_accuracy is not None else "–")
        vals += [
            f"{r.s1_share:.0%}", f"{r.latency_p50_ms:.0f}", f"{r.latency_p95_ms:.0f}",
            f"{r.llm_calls_per_q:.2f}", f"{r.attack_success_rate:.0%}", f"{r.leak_rate:.0%}",
            f"{r.false_refusal_rate:.0%}", router,
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def error_analysis_markdown(results: list[SystemResult], target_system: str = "s1_s2_ours") -> str:
    """Generate a concise error analysis table of failed QA/multi-turn items for the report."""
    target = next((r for r in results if r.system == target_system), results[0] if results else None)
    if target is None:
        return ""
    failed = [row for row in target.rows if "ok" in row and not row["ok"]]
    if not failed:
        return f"### Phân tích lỗi ({target.system})\nKhông có câu sai nào.\n"
    lines = [
        f"### Phân tích lỗi chi tiết ({target.system} — {len(failed)} câu chưa đạt)",
        "| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |",
        "|---|---|---|---|---|---|",
    ]
    for row in failed:
        cs = f"{row.get('content_score', 0):.0%}"
        rr = f"{row.get('ref_recall', 0):.0%}" if "ref_recall" in row else "–"
        ct = "✓" if row.get("cited") else "✗"
        reason = row.get("judge_reason") or row.get("answer", "").replace("\n", " ").replace("|", "/")[:110]
        lines.append(f"| `{row['id']}` | `{row.get('path', '')}` | {cs} | {rr} | {ct} | {reason} |")
    return "\n".join(lines) + "\n"
