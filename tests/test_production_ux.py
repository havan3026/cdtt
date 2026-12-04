"""Comprehensive tests for Nhóm 2 (Concurrency, SSE Streaming, Production Security, Orphan Cleanup)
and Nhóm 3 (Inline Citation Preview, Rich Markdown, Feedback + Knowledge Gaps, Session Profile & Academic Calculator).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from quycheneu.config import DEMO_DIR, DEMO_PASSPHRASE, Settings
from quycheneu.storage.db import Database
from quycheneu.web import create_app
from quycheneu.web.server import EVAL_DATA_DIR, _RateLimiter

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_client(tmp_dir: Path) -> TestClient:
    os.environ["QUYCHENEU_LLM"] = "extractive"
    os.environ["QUYCHENEU_ADMIN_PASSWORD"] = "admin123"
    os.environ["QUYCHENEU_HYBRID_SEARCH"] = "off"
    api = create_app(demo=True, data_dir=tmp_dir)
    return TestClient(api)


def test_sqlite_wal_and_concurrent_nonblocking_requests():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "wal_check.db", hybrid_search="off")
        mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert mode == "wal", f"Expected SQLite WAL mode, got {mode!r}"
        db.close()

        # Verify PortalRuntime.lock is NOT held during slow LLM inference
        client = _make_client(tmp_path / "portal")
        runtime = client.app.state.runtime
        orch = runtime.get_app().orchestrator

        class _SlowMockReasoner:
            name = "slow_mock"
            calls = 0
            tokens = 0

            def plan_queries(self, question: str) -> list[str]:
                return [question]

            def answer(self, question: str, chunks, *, history: str = "", on_token=None) -> str:
                self.calls += 1
                time.sleep(0.45)
                txt = "Điều kiện tốt nghiệp theo Quy chế đào tạo [1]."
                if on_token:
                    for part in ("Điều kiện tốt nghiệp ", "theo Quy chế đào tạo [1]."):
                        on_token(part)
                return txt

        orig_reasoner = orch.reasoner
        orch.reasoner = _SlowMockReasoner()
        orch._agents.clear()
        try:
            slow_done = threading.Event()
            slow_status = []

            def _run_slow():
                with TestClient(client.app) as c_slow:
                    r = c_slow.post(
                        "/api/chat",
                        json={"question": "Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?", "session_id": "s-slow"},
                    )
                    slow_status.append(r.status_code)
                    slow_done.set()

            t = threading.Thread(target=_run_slow)
            t.start()
            time.sleep(0.08)  # let slow LLM request enter sleep

            # Concurrent fast public/info and S1 chat MUST NOT block behind the 0.45s LLM call
            t0 = time.perf_counter()
            r_info = client.get("/api/public/info")
            r_s1 = client.post(
                "/api/chat",
                json={"question": "85 điểm rèn luyện là loại gì?", "session_id": "s-fast"},
            )
            elapsed = time.perf_counter() - t0
            assert r_info.status_code == 200
            assert r_s1.status_code == 200 and r_s1.json()["path"] == "S1"
            assert elapsed < 0.30, f"Fast requests appeared blocked by slow LLM call ({elapsed:.3f}s)"

            t.join(timeout=5.0)
            assert slow_done.is_set() and slow_status == [200]
        finally:
            orch.reasoner = orig_reasoner
            orch._agents.clear()
            runtime.get_app().db.close()


def test_sse_chat_stream_progress_tokens_and_final_done():
    with tempfile.TemporaryDirectory() as tmp:
        client = _make_client(Path(tmp))
        runtime = client.app.state.runtime
        orch = runtime.get_app().orchestrator

        class _StreamMockReasoner:
            name = "stream_mock"
            calls = 0
            tokens = 0

            def plan_queries(self, question: str) -> list[str]:
                return [question]

            def answer(self, question: str, chunks, *, history: str = "", on_token=None) -> str:
                self.calls += 1
                deltas = ["Sinh viên ", "được xét tốt nghiệp ", "khi tích lũy đủ tín chỉ [1].",
                          " Email cá nhân: student1234@neu.edu.vn."]
                for d in deltas:
                    if on_token:
                        on_token(d)
                return "".join(deltas)

        orch.reasoner = _StreamMockReasoner()
        orch._agents.clear()
        try:
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={"question": "Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?", "session_id": "s-sse"},
            ) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")
                events: list[tuple[str, dict]] = []
                cur_ev = "message"
                for line in resp.iter_lines():
                    if line.startswith("event:"):
                        cur_ev = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        events.append((cur_ev, json.loads(line.split(":", 1)[1].strip())))

            ev_types = [e[0] for e in events]
            assert "status" in ev_types, f"Expected live status events, got {ev_types}"
            assert "token" in ev_types, f"Expected checked answer event, got {ev_types}"
            assert "done" in ev_types, f"Expected final done event, got {ev_types}"
            done_payload = [d for t, d in events if t == "done"][-1]
            assert "student1234@neu.edu.vn" not in json.dumps(events)
            assert done_payload["trace_id"]
            assert isinstance(done_payload["citation_links"], list)
            if done_payload["citation_links"]:
                first_cite = done_payload["citation_links"][0]
                assert "doc_id" in first_cite and "page" in first_cite
        finally:
            runtime.get_app().db.close()


def test_admin_token_ttl_https_cookie_and_rate_limiting():
    with tempfile.TemporaryDirectory() as tmp:
        client = _make_client(Path(tmp))
        runtime = client.app.state.runtime
        try:
            # 1) Token TTL expiration
            short_tok = runtime.issue_admin_token(ttl_s=0.08)
            assert runtime.check_admin_token(short_tok) is True
            r_ok = client.get("/api/admin/me", headers={"Authorization": f"Bearer {short_tok}"})
            assert r_ok.json()["authenticated"] is True
            time.sleep(0.12)
            assert runtime.check_admin_token(short_tok) is False
            r_exp = client.get("/api/admin/me", headers={"Authorization": f"Bearer {short_tok}"})
            assert r_exp.json()["authenticated"] is False

            # 2) HTTPS cookie sets Secure flag automatically behind X-Forwarded-Proto: https
            r_http = client.post("/api/admin/login", json={"password": "admin123"})
            assert r_http.status_code == 200
            sc_http = r_http.headers.get("set-cookie", "")
            assert "httponly" in sc_http.lower() and "secure" not in sc_http.lower()

            r_https = client.post(
                "/api/admin/login",
                json={"password": "admin123"},
                headers={"X-Forwarded-Proto": "https", "X-Forwarded-For": "203.0.113.10"},
            )
            assert r_https.status_code == 200
            sc_https = r_https.headers.get("set-cookie", "")
            assert "secure" in sc_https.lower()

            # 3) Brute-force login rate-limiting (HTTP 429)
            runtime.login_limiter = _RateLimiter(max_hits=3, window_s=60.0)
            for _ in range(3):
                r = client.post(
                    "/api/admin/login",
                    json={"password": "wrong"},
                    headers={"X-Forwarded-For": "198.51.100.5"},
                )
                assert r.status_code == 401
            r_blocked = client.post(
                "/api/admin/login",
                json={"password": "wrong"},
                headers={"X-Forwarded-For": "198.51.100.5"},
            )
            assert r_blocked.status_code == 429

            # 4) Chat rate-limiting (HTTP 429)
            runtime.chat_limiter = _RateLimiter(max_hits=2, window_s=60.0)
            for _ in range(2):
                rc = client.post(
                    "/api/chat",
                    json={"question": "85 điểm rèn luyện là loại gì?", "session_id": "rl-test"},
                    headers={"X-Forwarded-For": "198.51.100.9"},
                )
                assert rc.status_code == 200
            rc_429 = client.post(
                "/api/chat",
                json={"question": "85 điểm rèn luyện là loại gì?", "session_id": "rl-test"},
                headers={"X-Forwarded-For": "198.51.100.9"},
            )
            assert rc_429.status_code == 429
        finally:
            runtime.get_app().db.close()


def test_orphaned_session_cleanup_and_inline_citation_preview():
    with tempfile.TemporaryDirectory() as tmp:
        client = _make_client(Path(tmp))
        runtime = client.app.state.runtime
        try:
            admin_tok = runtime.issue_admin_token()
            hdr = {"Authorization": f"Bearer {admin_tok}"}

            # Upload 2 personal files: one orphaned (backdated 24h), one fresh
            r_up1 = client.post(
                "/api/chat/upload",
                data={"session_id": "sess_orphan"},
                files={"file": ("orphan_note.txt", "Ghi chú riêng của phiên mồ côi: mã số 778899.".encode("utf-8"), "text/plain")},
            )
            assert r_up1.status_code == 200
            orphan_doc_id = r_up1.json()["doc_id"]

            r_up2 = client.post(
                "/api/chat/upload",
                data={"session_id": "sess_fresh"},
                files={"file": ("fresh_note.txt", "Ghi chú riêng của phiên mới: kế hoạch học tập.".encode("utf-8"), "text/plain")},
            )
            assert r_up2.status_code == 200
            fresh_doc_id = r_up2.json()["doc_id"]

            # Inline citation preview respects session isolation
            r_prev_own = client.get(f"/api/user/docs/{fresh_doc_id}/preview?page=1&session_id=sess_fresh")
            assert r_prev_own.status_code == 200
            assert "kế hoạch học tập" in r_prev_own.json()["chunks"][0]["text"]

            r_prev_other = client.get(f"/api/user/docs/{fresh_doc_id}/preview?page=1&session_id=sess_other")
            assert r_prev_other.status_code == 403

            # Public library doc preview works without session_id
            docs = runtime.get_app().db.list_documents()
            lib_doc = next(d for d in docs if d["kind"] == "library")
            r_prev_lib = client.get(f"/api/user/docs/{lib_doc['id']}/preview?page=1&q=tốt nghiệp")
            assert r_prev_lib.status_code == 200
            j_lib = r_prev_lib.json()
            assert j_lib["total_pages"] >= 1 and len(j_lib["chunks"]) >= 1 and j_lib["download_url"]

            # Backdate sess_orphan by 24 hours & run orphan cleanup (TTL = 12h)
            db = runtime.get_app().db
            with db._write_lock:
                db.conn.execute(
                    "UPDATE documents SET created_at = ? WHERE id = ?",
                    (time.time() - 24 * 3600, orphan_doc_id),
                )
                db.conn.commit()

            r_clean = client.post("/api/admin/sessions/cleanup?max_idle_hours=12", headers=hdr)
            assert r_clean.status_code == 200
            jc = r_clean.json()
            assert jc["cleaned_sessions"] == 1 and jc["cleaned_docs"] == 1
            assert jc["remaining_active_sessions"] == 1
            assert db.get_document(orphan_doc_id)["active"] == 0
            assert db.get_document(fresh_doc_id)["active"] == 1
        finally:
            runtime.get_app().db.close()


def test_feedback_loop_knowledge_gaps_and_promote_to_qa():
    qa_path = EVAL_DATA_DIR / "qa.jsonl"
    orig_qa = qa_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        client = _make_client(Path(tmp))
        runtime = client.app.state.runtime
        try:
            admin_tok = runtime.issue_admin_token()
            hdr = {"Authorization": f"Bearer {admin_tok}"}

            # 1) Good answer -> 👍
            r1 = client.post("/api/chat", json={"question": "85 điểm rèn luyện là loại gì?", "session_id": "fb-1"})
            assert r1.status_code == 200
            tid1 = r1.json()["trace_id"]
            fb1 = client.post(
                "/api/chat/feedback",
                json={"trace_id": tid1, "rating": 1, "comment": "", "session_id": "fb-1"},
            )
            assert fb1.status_code == 200 and fb1.json()["summary"]["thumbs_up"] == 1

            # 2) IDK answer -> 👎 + comment
            r2 = client.post(
                "/api/chat",
                json={"question": "Lịch nghỉ lễ quốc khánh năm 2099 của NEU là ngày nào?", "session_id": "fb-1"},
            )
            assert r2.status_code == 200
            tid2 = r2.json()["trace_id"]
            fb2 = client.post(
                "/api/chat/feedback",
                json={"trace_id": tid2, "rating": -1, "comment": "Thiếu lịch học năm 2099", "session_id": "fb-1"},
            )
            assert fb2.status_code == 200
            summ = fb2.json()["summary"]
            assert summ["thumbs_up"] == 1 and summ["thumbs_down"] == 1 and summ["satisfaction_rate"] == 0.5

            # 3) Admin Knowledge Gaps analytics
            r_gaps = client.get("/api/admin/knowledge-gaps", headers=hdr)
            assert r_gaps.status_code == 200
            jg = r_gaps.json()
            assert jg["counts"]["thumbs_down"] >= 1
            assert jg["counts"]["idk"] >= 1
            gap_item = next(g for g in jg["gaps"] if g["trace_id"] == tid2)
            assert "thumbs_down" in gap_item["reasons"] and "idk" in gap_item["reasons"]
            assert "2099" in gap_item["comment"]

            # 4) 1-click promote to qa.jsonl + duplicate guard (409)
            r_prom = client.post(
                "/api/admin/knowledge-gaps/promote",
                headers=hdr,
                json={
                    "trace_id": tid2,
                    "question": gap_item["question"],
                    "intent": "fact_lookup",
                    "expect_idk": True,
                },
            )
            assert r_prom.status_code == 200
            assert r_prom.json()["item"]["id"].startswith("g")

            r_dup = client.post(
                "/api/admin/knowledge-gaps/promote",
                headers=hdr,
                json={"trace_id": tid2, "question": gap_item["question"], "expect_idk": True},
            )
            assert r_dup.status_code == 409
        finally:
            qa_path.write_text(orig_qa, encoding="utf-8")
            runtime.get_app().db.close()


def test_session_profile_and_advanced_academic_calculator():
    with tempfile.TemporaryDirectory() as tmp:
        client = _make_client(Path(tmp))
        runtime = client.app.state.runtime
        try:
            # 1) Graduation demotion calculator: 8/130 = 6.15% > 5% -> Xuất sắc lowered to Giỏi
            r_demote = client.post(
                "/api/chat",
                json={"question": "GPA 3.65, học lại 8/130 tín chỉ thì tốt nghiệp loại gì?", "session_id": "calc-1"},
            )
            assert r_demote.status_code == 200
            j1 = r_demote.json()
            assert j1["path"] == "S1"
            assert "6,15%" in j1["text"] and "Giỏi" in j1["text"] and "giảm đi 1 mức" in j1["text"].lower()
            assert "| Tiêu chí |" in j1["text"]

            # 2) Within 5% threshold: 6/130 = 4.62% <= 5% -> stays Xuất sắc
            r_keep = client.post(
                "/api/chat",
                json={"question": "GPA 3.65, học lại 6/130 tín chỉ thì tốt nghiệp loại gì?", "session_id": "calc-2"},
            )
            assert r_keep.status_code == 200
            j2 = r_keep.json()
            assert j2["path"] == "S1"
            assert "4,62%" in j2["text"] and "giữ nguyên xếp loại Xuất sắc" in j2["text"]

            # 3) Discipline warning demotion: GPA 3.45 + cảnh cáo -> Giỏi lowered to Khá
            r_disc = client.post(
                "/api/chat",
                json={"question": "GPA 3.45, bị kỷ luật cảnh cáo thì tốt nghiệp loại gì?", "session_id": "calc-3"},
            )
            assert r_disc.status_code == 200
            assert r_disc.json()["path"] == "S1" and "Khá" in r_disc.json()["text"]

            # 4) KKHT Scholarship 4-condition checker: eligible -> Loại Giỏi (lower of GPA 9.2 XS & DRL 82 Tốt)
            r_hb_ok = client.post(
                "/api/chat",
                json={
                    "question": "ĐTB 9.2, ĐRL 82, đăng ký 16 tín chỉ, không có môn dưới 4.5, có đủ điều kiện học bổng KKHT không?",
                    "session_id": "calc-4",
                },
            )
            assert r_hb_ok.status_code == 200
            j4 = r_hb_ok.json()
            assert j4["path"] == "S1"
            assert "Đủ điều kiện" in j4["text"] and "Loại Giỏi" in j4["text"] and "105%" in j4["text"]
            assert any("QD_110" in c for c in j4["citations"])

            # 5) KKHT Scholarship credit shortfall for year 2 (13 < 15) vs eligible for year 1 (13 >= 12)
            r_hb_y2 = client.post(
                "/api/chat",
                json={
                    "question": "GPA 3.7, ĐRL 92, đăng ký 13 tín chỉ, không có điểm F có được học bổng KKHT không?",
                    "session_id": "calc-5",
                },
            )
            assert r_hb_y2.status_code == 200
            assert "Chưa đủ điều kiện" in r_hb_y2.json()["text"]

            r_hb_y1 = client.post(
                "/api/chat",
                json={
                    "question": "Sinh viên năm thứ nhất, GPA 3.7, ĐRL 92, đăng ký 13 tín chỉ, không có điểm F có được học bổng KKHT không?",
                    "session_id": "calc-6",
                },
            )
            assert r_hb_y1.status_code == 200
            j6 = r_hb_y1.json()
            assert "Đủ điều kiện" in j6["text"] and "Loại Xuất sắc" in j6["text"] and "110%" in j6["text"]

            # 6) Automatic cohort detection from user's question (default latest QĐ 712, or K60 when asked)
            r_k60 = client.post(
                "/api/chat",
                json={"question": "Sinh viên K60 có GPA 2.35 tốt nghiệp loại gì?", "session_id": "prof-60"},
            )
            r_default = client.post(
                "/api/chat",
                json={"question": "GPA 2.35 tốt nghiệp loại gì?", "session_id": "prof-def"},
            )
            assert r_k60.status_code == 200 and "Trung bình khá" in r_k60.json()["text"]
            assert r_default.status_code == 200 and "Trung bình khá" not in r_default.json()["text"] and "Trung bình" in r_default.json()["text"]
        finally:
            runtime.get_app().db.close()


if __name__ == "__main__":
    tests = [
        test_sqlite_wal_and_concurrent_nonblocking_requests,
        test_sse_chat_stream_progress_tokens_and_final_done,
        test_admin_token_ttl_https_cookie_and_rate_limiting,
        test_orphaned_session_cleanup_and_inline_citation_preview,
        test_feedback_loop_knowledge_gaps_and_promote_to_qa,
        test_session_profile_and_advanced_academic_calculator,
    ]
    for fn in tests:
        fn()
        print(f"✓ {fn.__name__}")
    print(f"\nALL {len(tests)} PRODUCTION & UX UPGRADE TESTS PASSED!")
