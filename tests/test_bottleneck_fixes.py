"""Regression tests verifying all system bottleneck fixes (concurrency, DB indexes/leaks, streaming, reload)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from quycheneu.agent.system2 import System2Agent
from quycheneu.app import build_app
from quycheneu.config import Settings
from quycheneu.decision.policy_lookup import lookup_policy
from quycheneu.decision.rules import RulesEngine
from quycheneu.graph import KnowledgeGraph
from quycheneu.ingest import ingest_file
from quycheneu.llm.base import llm_usage_scope, record_llm_usage
from quycheneu.observability import Tracer
from quycheneu.storage.db import Database
from quycheneu.types import Chunk
from quycheneu.web import create_app


def test_sqlite_indexes_trace_stats_and_pruning(tmp_path: Path):
    db = Database(tmp_path / "idx.db", hybrid_search="off")
    try:
        idx_names = {
            r[0]
            for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        expected = {
            "idx_chunks_doc_id",
            "idx_chunks_doc_page",
            "idx_facts_doc_id",
            "idx_documents_active_scope",
            "idx_documents_doc_number",
            "idx_traces_ts",
            "idx_traces_path_ts",
            "idx_audit_action_id",
        }
        assert expected <= idx_names, f"Missing SQLite indexes: {expected - idx_names}"

        # Verify SQL-aggregated trace_stats() and retention pruning
        now = time.time()
        for i in range(10):
            db.add_trace({
                "trace_id": f"t-{i:02d}",
                "ts": now - (10 - i),
                "question": f"q{i}",
                "path": "S1" if i < 6 else ("S2" if i < 9 else "BLOCKED"),
                "intent": "fact_lookup",
                "confidence": 0.9,
                "latency_ms": float((i + 1) * 10),  # 10..100 -> median = 55.0
                "llm_calls": 0,
                "llm_tokens": 0,
                "steps": "[]",
            })
        st = db.trace_stats()
        assert st == {"total": 10, "s1": 6, "s2": 3, "blocked": 1, "p50_ms": 55.0}, st

        res = db.prune_old_records(max_traces=4, max_audit=10)
        assert res["traces"] == 6
        assert db.trace_stats()["total"] == 4
    finally:
        db.close()


def test_sqlite_connection_reaping_prevents_fd_leak(tmp_path: Path):
    db = Database(tmp_path / "leak.db", hybrid_search="off")
    try:
        def _ephemeral_query():
            db.conn.execute("SELECT 1").fetchone()

        threads = [threading.Thread(target=_ephemeral_query) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Dead ephemeral threads' connections must be reaped automatically (only main thread conn remains).
        assert db.active_connection_count() <= 2, f"Leaked connections: {db.active_connection_count()}"
    finally:
        db.close()


def test_safe_reload_does_not_close_inflight_database(tmp_path: Path):
    os.environ["QUYCHENEU_LLM"] = "extractive"
    os.environ["QUYCHENEU_HYBRID_SEARCH"] = "off"
    api = create_app(demo=False, data_dir=tmp_path / "portal")
    runtime = api.state.runtime
    entered = threading.Event()
    proceed = threading.Event()
    errors: list[Exception] = []

    def _inflight():
        try:
            with runtime.use_app() as app:
                entered.set()
                proceed.wait(timeout=5.0)
                # Must still succeed even though reload() already swapped runtime._app!
                app.db.conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        except Exception as exc:
            errors.append(exc)

    try:
        t = threading.Thread(target=_inflight)
        t.start()
        assert entered.wait(timeout=5.0)
        old_app = runtime.get_app()
        runtime.reload()
        assert runtime.get_app() is not old_app
        proceed.set()
        t.join(timeout=5.0)
        assert not errors, f"In-flight query failed during reload: {errors}"
        # After in-flight exits, retired app is cleaned up automatically
        assert id(old_app) not in runtime._retired_apps
    finally:
        runtime.shutdown()


def test_answer_sources_called_once_and_guarded_sentence_streaming(tmp_path: Path):
    # 1) Verify System2Agent does not invoke answer_sources() twice
    src = Chunk(
        id=1, doc_id=1, doc_title="QĐ 712", page=15,
        text="Sinh viên được xét tốt nghiệp khi tích lũy đủ tín chỉ theo quy định.",
    )
    source_calls = []

    def _answer_sources(q, chunks):
        source_calls.append(len(chunks))
        return chunks[:1]

    emitted_before_second_sentence = []

    class _TwoSentenceReasoner:
        name = "ollama"
        calls = 0
        tokens = 0

        @staticmethod
        def answer_sources(q, chunks):
            return _answer_sources(q, chunks)

        def answer(self, q, chunks, *, history="", on_token=None, prepared=False):
            assert prepared is True
            self.calls += 1
            if on_token:
                on_token("Sinh viên được xét tốt nghiệp khi tích lũy đủ tín chỉ [1]. ")
                on_token("Email riêng: ")
                # Sentence 1 should already have been flushed live before sentence 2 finishes!
                emitted_before_second_sentence.append(len(streamed_tokens))
                on_token("private9999@neu.edu.vn.")
            return "Sinh viên được xét tốt nghiệp khi tích lũy đủ tín chỉ [1]. Email riêng: private9999@neu.edu.vn."

    streamed_tokens: list[str] = []
    from quycheneu.decision.grounding import Grounder

    db = SimpleNamespace(courses=lambda: [], search=lambda *a, **k: [src])
    agent = System2Agent(db, _TwoSentenceReasoner(), RulesEngine(), use_tools=False)
    draft = agent.run(
        "Điều kiện tốt nghiệp?",
        Tracer(),
        on_token=streamed_tokens.append,
        stream_grounder=Grounder(rule="lexical"),
        stream_threshold=0.5,
    )
    assert len(source_calls) == 1, f"Expected answer_sources once, got {len(source_calls)}"
    assert draft.streamed is True
    assert emitted_before_second_sentence == [1], f"Expected sentence 1 streamed live early, got {emitted_before_second_sentence}"
    joined = "".join(streamed_tokens)
    assert "tích lũy đủ tín chỉ" in joined
    assert "private9999@neu.edu.vn" not in joined


def test_thread_local_llm_usage_and_session_eviction_and_policy_lookup(tmp_path: Path):
    # 1) Thread-isolated usage scope
    results: dict[int, int] = {}

    def _worker(idx: int, n_calls: int):
        with llm_usage_scope() as bucket:
            for _ in range(n_calls):
                record_llm_usage(calls=1, tokens=100)
                time.sleep(0.01)
            results[idx] = bucket["calls"]

    ts = [threading.Thread(target=_worker, args=(i, i + 1)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert results == {0: 1, 1: 2, 2: 3, 3: 4}

    # 2) Orchestrator LRU session eviction + lock cleanup + policy_lookup safe fallthrough
    app = build_app(Settings(data_dir=tmp_path, llm_backend="extractive", passphrase="test"))
    try:
        assert lookup_policy("Điều kiện tốt nghiệp?", None, app.db, app.orchestrator.engine) is None
        orch = app.orchestrator
        orch._max_cached_sessions = 5
        for i in range(8):
            orch.get_memory(f"sess-{i}")
        assert len(orch._sessions) <= 5
        orch.end_session("sess-7")
        assert "sess-7" not in orch._sessions
        assert "sess-7" not in orch._session_locks
        # Backdate remaining sessions & prune
        for sid in list(orch._session_last_used):
            orch._session_last_used[sid] = time.time() - 48 * 3600
        pruned = orch.prune_idle_sessions(max_idle_hours=12.0)
        assert pruned >= 1 and len(orch._sessions) == 0
    finally:
        app.db.close()


def test_vector_index_auto_embeds_on_ingest_and_graph_schema_cached(tmp_path: Path):
    def _mock_embed(texts, is_query):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    db = Database(tmp_path / "vec.db", hybrid_search="on", embedder=_mock_embed)
    from quycheneu.vault import Vault

    vault = Vault(tmp_path / "vault", "pass")
    try:
        f = tmp_path / "doc1.txt"
        f.write_text("Điều 1. Quy định về chuẩn đầu ra ngoại ngữ tại NEU.", encoding="utf-8")
        ingest_file(f, db, vault, kind="library")
        assert db.vector_index.indexed_count() >= 1
        assert db._kg_schema_ready is True
        kg = KnowledgeGraph(db)
        assert kg.counts().get("Document", 0) >= 1
    finally:
        db.close()


def test_admin_settings_accepts_adaptive_grounding_policy(tmp_path: Path, monkeypatch):
    from quycheneu import config as cfg_mod

    tmp_env = tmp_path / ".env"
    monkeypatch.setattr(cfg_mod, "ENV_FILE", tmp_env)
    monkeypatch.setenv("QUYCHENEU_LLM", "extractive")
    monkeypatch.setenv("QUYCHENEU_ADMIN_PASSWORD", "admin123")
    monkeypatch.setenv("QUYCHENEU_HYBRID_SEARCH", "off")
    orig_pol = os.environ.get("QUYCHENEU_GROUNDING_POLICY")
    api = create_app(demo=False, data_dir=tmp_path / "portal")
    runtime = api.state.runtime
    try:
        client = TestClient(api)
        tok = runtime.issue_admin_token()
        resp = client.post(
            "/api/admin/settings",
            json={"grounding_policy": "adaptive"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert resp.status_code == 200, resp.text
        assert "QUYCHENEU_GROUNDING_POLICY" in resp.json()["updated"]
        assert "QUYCHENEU_GROUNDING_POLICY=adaptive" in tmp_env.read_text(encoding="utf-8")
    finally:
        runtime.shutdown()
        if orig_pol is None:
            os.environ.pop("QUYCHENEU_GROUNDING_POLICY", None)
        else:
            os.environ["QUYCHENEU_GROUNDING_POLICY"] = orig_pol


def test_k60_vs_k66_graduation_comparison_and_cross_reference_resolution():
    from quycheneu.config import DEMO_DIR, DEMO_PASSPHRASE

    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase=DEMO_PASSPHRASE))
    try:
        q = "Sinh viên K60 và K66 xếp loại tốt nghiệp khác nhau như thế nào?"
        # 1) S2 search on K66 MUST follow Điều 18 khoản 5 -> khoản 2 Điều 14 cross-reference in QD 368
        hits66 = app.db.search(q, k=2, kind="library", cohort=66, cohort_scoped=True)
        assert any("368" in h.doc_title and h.page == 14 and "3,60" in h.text and "2,49" in h.text for h in hits66), (
            f"Expected cross-referenced QD 368 p.14 (Điều 14 khoản 2) in K66 hits, got {[(h.doc_title, h.page) for h in hits66]}"
        )
        # 2) Full S1+S2 answer must directly compare K60 (5 tiers) vs K66 (4 tiers) with real citations
        ans = app.orchestrator.handle(q, mode="ours")
        assert ans.path == "S1" and ans.intent == "compare"
        assert "Trung bình khá" in ans.text and "2,25" in ans.text and "2,49" in ans.text
        assert "QĐ 1212" in ans.text and "QĐ 368" in ans.text
        assert any("1212" in c for c in ans.citations)
        assert any("368" in c and "p.14" in c for c in ans.citations)
        # Ensure Markdown table rows have no extra unescaped pipe delimiters inside cells
        for line in ans.text.splitlines():
            if line.startswith("|"):
                assert line.count("|") == 4, f"Malformed markdown table row: {line}"
    finally:
        app.db.close()


def test_policy_lookup_and_ollama_quality_speed_upgrades():
    from quycheneu.config import DEMO_DIR, DEMO_PASSPHRASE
    from quycheneu.decision.grounding import Grounder
    from quycheneu.guardrails import ground_answer
    from quycheneu.llm.ollama import OllamaReasoner
    from quycheneu.types import Chunk

    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase=DEMO_PASSPHRASE))
    try:
        # 1) Fast S1 policy_lookup rules (0 LLM calls, verified citations)
        a_hoan = app.orchestrator.handle("gãy chân hôm thi cuối kỳ phải làm gì")
        assert a_hoan.path == "S1" and a_hoan.llm_calls == 0
        assert "hoãn thi" in a_hoan.text.lower() and "phòng 211" in a_hoan.text.lower() and "minhpd@neu.edu.vn" in a_hoan.text
        assert any("18.Hoãn thi" in c for c in a_hoan.citations)

        a_blts = app.orchestrator.handle("thí sinh trúng tuyển bị tai nạn có được bảo lưu kết quả tuyển sinh không")
        assert a_blts.path == "S1" and a_blts.llm_calls == 0
        assert "3 năm" in a_blts.text and "htha@neu.edu.vn" in a_blts.text
        assert any("715" in c for c in a_blts.citations)

        a_hsa = app.orchestrator.handle("Em thi HSA 82 điểm có đủ điều kiện nộp hồ sơ xét tuyển kết hợp vào NEU năm 2025 không?")
        assert a_hsa.path == "S1" and "chưa đạt" in a_hsa.text.lower() and "85" in a_hsa.text

        a_warn = app.orchestrator.handle("Mấy lần cảnh báo học tập thì bị buộc thôi học?")
        assert a_warn.path == "S1" and "2 lần liên tiếp" in a_warn.text and "3 lần không liên tiếp" in a_warn.text

        a_intern = app.orchestrator.handle("Em tích lũy 95/130 tín chỉ có đủ điều kiện đăng ký thực tập tốt nghiệp không?")
        assert a_intern.path == "S1" and "73,08%" in a_intern.text and "75%" in a_intern.text

        a_kl = app.orchestrator.handle("Khóa luận tốt nghiệp mấy tín chỉ và chấm điểm thế nào?")
        assert a_kl.path == "S1" and "10 tín chỉ" in a_kl.text and "03 thành viên" in a_kl.text

        a_yr = app.orchestrator.handle("Em tích lũy được 70 tín chỉ, chương trình 130 tín chỉ thì xếp trình độ năm học thứ mấy?")
        assert a_yr.path == "S1" and "năm thứ ba" in a_yr.text.lower()

        a_qt21 = app.orchestrator.handle("Thắc mắc về điểm trên hệ thống PSC-UIS thì liên hệ ai?")
        assert a_qt21.path == "S1" and "minhpd@neu.edu.vn" in a_qt21.text and "Phạm Đức Minh" in a_qt21.text

        a_qt08 = app.orchestrator.handle("Thủ tục xin thôi học theo yêu cầu và nơi nhận quyết định ở đâu?")
        assert a_qt08.path == "S1" and "giangln@neu.edu.vn" in a_qt08.text and "Nhà A1" in a_qt08.text

        a_turnitin = app.orchestrator.handle("tỷ lệ turnitin bao nhiêu là đạt yêu cầu")
        assert a_turnitin.path == "S1" and "25%" in a_turnitin.text and "30 từ" in a_turnitin.text and "1%" in a_turnitin.text
        assert any("1786" in c and "p.5" in c for c in a_turnitin.citations)
        a_plag30 = app.orchestrator.handle("làm khóa luận tốt nghiệp bị phát hiện sao chép 30% thì bị xử lý thế nào")
        assert a_plag30.path == "S1" and "30%" in a_plag30.text and "viết lại" in a_plag30.text.lower()
        assert any("1786" in c and "p.11" in c for c in a_plag30.citations)
        turnitin_hits = app.db.search("tỷ lệ turnitin bao nhiêu là đạt yêu cầu", k=5)
        assert any("1786" in h.doc_title and h.page == 5 and "25%" in h.text for h in turnitin_hits[:2]), (
            f"Expected QĐ 1786 p.5 (25% rule) in top 2, got {[(h.doc_title, h.page) for h in turnitin_hits[:3]]}"
        )

        # 2) Ollama smart distractor pruning keeps prompts lean and drops off-topic 3rd chunks
        ollama = OllamaReasoner(model="qwen2.5:3b")

        hb_hits = app.db.search("giảm đi một mức xếp loại tốt nghiệp khi nào", k=5)
        assert not any(h.page == 15 and "QD_712" in h.doc_title for h in hb_hits[:2]), (
            f"QD_712 p.20 already inlines scale; should not inject p.15 Điều 14: {[(h.doc_title, h.page) for h in hb_hits[:3]]}"
        )
        hb_prep = ollama.answer_sources("hạ bằng khi nào", hb_hits)
        assert len(hb_prep) == 1 and "QD_712" in hb_prep[0].doc_title and hb_prep[0].page == 20, (
            f"Expected single clean QD_712 p.20 for 'hạ bằng khi nào', got {[(c.doc_title, c.page) for c in hb_prep]}"
        )

        preg_hits = app.db.search("mình lỡ có bầu rồi thì có được đi học tiếp không", k=5)
        preg_prep = ollama.answer_sources("mình lỡ có bầu rồi thì có được đi học tiếp không", preg_hits)
        assert all("gdqp" not in c.doc_title.lower() for c in preg_prep), (
            f"GDQP-AN distractor leaked into pregnancy prompt: {[c.doc_title for c in preg_prep]}"
        )

        acc_hits = app.db.search("mình bị xe tông không đi học được thì phải làm sao", k=5)
        acc_prep = ollama.answer_sources("mình bị xe tông không đi học được thì phải làm sao", acc_hits)
        assert all(not (c.page == 16 and "QD_712" in c.doc_title) for c in acc_prep), (
            f"Điều 15 distractor leaked into accident leave prompt: {[(c.doc_title, c.page) for c in acc_prep]}"
        )

        # Surgery / cannot attend school -> Điều 20 + 6.Nghỉ học tạm thời (NEVER QD_111 kỷ luật / hình phạt tù!)
        for q_med in (
            "mình phải phẫu thuật ổ bụng trong thời gian tới không đến trường được thì phải làm gì",
            "em đi mổ ruột thừa không lên lớp được một thời gian thì làm thế nào",
        ):
            med_hits = app.db.search(q_med, k=5)
            assert any("nghỉ học tạm thời" in h.text.lower() for h in med_hits[:2]), (
                f"Expected Điều 20 / Nghỉ học tạm thời in top 2 for {q_med!r}, got {[(h.doc_title, h.page) for h in med_hits[:3]]}"
            )
            assert all("qd_111" not in h.doc_title.lower() for h in med_hits[:2]), (
                f"QD_111 disciplinary chunk leaked into {q_med!r}: {[(h.doc_title, h.page) for h in med_hits[:3]]}"
            )

        att_hits = app.db.search("điểm chuyên cần 5 có được đi thi không", k=5)
        assert any(c.page == 13 and "được dự thi kết thúc học phần" in c.text.lower() for c in att_hits[:2]), (
            f"Expected Điều 12 p.13 in top 2 for attendance eligibility, got {[(c.doc_title, c.page) for c in att_hits[:3]]}"
        )

        # 3) G2 trim rejects dangling back-reference fragments after dropping the threshold sentence
        src = Chunk(id=1, doc_id=1, doc_title="Quy định", page=2,
                    text="Người học phải đạt điểm chuyên cần từ 5 điểm trở lên, nếu không đạt bị cấm dự thi.")
        res = ground_answer(
            "Điểm chuyên cần phải đạt 99% mới được thi. Hệ quả: Người học bị cấm dự thi nếu không đạt ngưỡng này.",
            [src],
            Grounder(rule="lexical"),
            policy="trim",
        )
        assert not res.verdict.passed and res.text == "", f"Dangling fragment should fail G2: {res}"
    finally:
        app.db.close()


def test_reranker_hierarchy_context_and_g2_answer_relevance(tmp_path: Path):
    from quycheneu.decision.grounding import Grounder
    from quycheneu.guardrails import check_answer_relevance, ground_answer
    from quycheneu.storage.reranker import CrossEncoderReranker
    from quycheneu.types import Chunk

    # 1) Cross-Encoder Reranker lifts true answer above an empty BM25-heavy table row while preserving version tiers
    def _mock_rerank(query: str, passages):
        if "trùng lặp" in query:
            return [0.95 if "25%" in p else 0.05 for p in passages]
        return [0.95 if "bệnh viện" in p else 0.05 for p in passages]

    db = Database(
        tmp_path / "hier.db",
        hybrid_search="off",
        reranker_mode="on",
        reranker=_mock_rerank,
    )
    try:
        doc_id = db.add_document(
            title="1786_Liem_chinh_hoc_thuat",
            path="/tmp/1786.pdf",
            sha256="sha-1786-test",
            kind="library",
            doc_type="regulation",
            course=None,
            sensitive=False,
            vault_file=None,
            doc_number="1786/QĐ-ĐHKTQD",
        )
        db.add_chunks(doc_id, [
            (
                12,
                "Phụ lục 3: Chỉnh sửa bài viết để tỷ lệ trùng lặp đạt yêu cầu quy định. "
                "Tỷ lệ trùng lặp đạt yêu cầu quy định theo hướng dẫn.",
                "Phụ lục 3",
            ),
            (
                12,
                "Phụ lục 3 tiếp theo: Tỷ lệ trùng lặp đạt yêu cầu quy định cho chuyên đề tiến sĩ.",
                "Phụ lục 3",
            ),
            (
                5,
                "Điều 6. Xử lý vi phạm liêm chính học thuật\n"
                "Mức độ trùng lặp trên 25% nội dung toàn bộ sản phẩm bị coi là vi phạm quy định.",
                "Điều 6. Xử lý vi phạm liêm chính học thuật",
            ),
        ])
        hits = db.search("tỷ lệ trùng lặp đạt yêu cầu quy định là bao nhiêu", k=3)
        assert hits and hits[0].page == 5 and "25%" in hits[0].text, (
            f"Expected reranker to lift p.5 (25%) to #1, got {[(h.page, h.text[:60]) for h in hits]}"
        )

        # 2) Parent-article hierarchy context is prepended when retrieving a mid-article child list chunk solo
        doc2 = db.add_document(
            title="QD_712_Hier",
            path="/tmp/712.pdf",
            sha256="sha-712-hier",
            kind="library",
            doc_type="regulation",
            course=None,
            sensitive=False,
            vault_file=None,
            doc_number="712/QĐ-ĐHKTQD",
        )
        db.add_chunks(doc2, [
            (
                21,
                "Điều 20. Nghỉ học tạm thời, thôi học\n"
                "2. Sinh viên được xin nghỉ học tạm thời và bảo lưu kết quả đã học trong các trường hợp sau:",
                "Điều 20. Nghỉ học tạm thời, thôi học",
            ),
            (
                22,
                "c) Bị ốm, thai sản hoặc tai nạn phải điều trị thời gian dài có chứng nhận y tế của bệnh viện.",
                "Điều 20. Nghỉ học tạm thời, thôi học",
            ),
        ])
        child_hits = db.search("điều trị thời gian dài có chứng nhận y tế bệnh viện", k=1)
        assert child_hits
        assert "Điều 20. Nghỉ học tạm thời" in child_hits[0].text and "các trường hợp sau:" in child_hits[0].text, (
            f"Expected parent article lead-in prepended to child chunk, got:\n{child_hits[0].text}"
        )
    finally:
        db.close()

    # 3) G2 Answer-Relevance rejects 100%-faithful but 100%-off-topic replies (e.g. prison sentence for surgery)
    offtopic_chunk = Chunk(
        id=238,
        doc_id=5,
        doc_title="QD_111_Quy_che_cong_tac_nguoi_hoc",
        page=17,
        text="Nếu bạn vi phạm quy định pháp luật đặc biệt nghiêm trọng hoặc bị áp dụng hình phạt tù thì phải thôi học.",
    )
    res_off = ground_answer(
        "Nếu bạn vi phạm quy định pháp luật đặc biệt nghiêm trọng hoặc bị áp dụng hình phạt tù thì phải thôi học [1].",
        [offtopic_chunk],
        Grounder(rule="lexical"),
        policy="trim",
        question="mình phải phẫu thuật ổ bụng trong thời gian tới không đến trường được thì phải làm gì",
    )
    assert not res_off.verdict.passed and res_off.text == "", f"Off-topic disciplinary reply must fail G2: {res_off}"
    assert "off-topic" in res_off.verdict.detail.lower()

    # Cross-encoder relevance check rejects arbitrary semantic mismatch while allowing genuine answers
    mock_ce = CrossEncoderReranker(scorer=lambda q, ps: [0.005 if "học phí" in p else 0.85 for p in ps])
    ok_bad, _, _ = check_answer_relevance("Điều kiện dự thi cuối kỳ là gì?", "Mức học phí năm học 2025 là 18 triệu.", reranker=mock_ce)
    ok_good, _, _ = check_answer_relevance("Điều kiện dự thi cuối kỳ là gì?", "Sinh viên cần đạt điểm chuyên cần từ 5 điểm trở lên.", reranker=mock_ce)
    assert not ok_bad and ok_good
