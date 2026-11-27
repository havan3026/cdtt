"""Command-line interface.

    quycheneu ui --demo              mở giao diện web với bộ 76 văn bản Quy chế Học vụ NEU
    quycheneu ui                     mở giao diện web với thư viện tài liệu của bạn
    quycheneu add <files/folders>    nạp file hoặc thư mục tài liệu
    quycheneu ask "question"         hỏi trực tiếp từ terminal
    quycheneu docs | facts | audit   xem danh sách văn bản, bảng facts, nhật ký kiểm toán
    quycheneu traces | trace <id>    xem lịch sử truy vết chi tiết từng bước xử lý
    quycheneu index-vectors --demo   tạo chỉ mục vector tiếng Việt cho Hybrid Search (BM25 + Dense + RRF)
    quycheneu eval                   chạy bộ đánh giá Học vụ NEU
    quycheneu experiment list|run    chạy thí nghiệm lặp lại được (experiments/configs/)
"""

from __future__ import annotations

import argparse
import getpass
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from quycheneu.config import DEMO_DIR, DEMO_PASSPHRASE, Settings
from quycheneu.ingest.parsers import SUPPORTED, UnsupportedFileError
from quycheneu.llm import LLMUnavailableError, ollama_status
from quycheneu.vault import VaultLockedError

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DATA = REPO_ROOT / "evals" / "data"
UI_DIR = Path(__file__).resolve().parent / "ui"


# ---- helpers -------------------------------------------------------------------------------
def _use_demo() -> None:
    """Point quycheneu at the demo folder, loading the NEU demo dataset the first time."""
    os.environ["QUYCHENEU_DATA_DIR"] = str(DEMO_DIR)
    os.environ["QUYCHENEU_PASSPHRASE"] = DEMO_PASSPHRASE
    from quycheneu.app import build_app
    from quycheneu.demo import load_manifest

    app = build_app()
    if not app.db.list_documents():
        print(f"Đang nạp dữ liệu mẫu Học vụ NEU vào {DEMO_DIR} ...")
        for r in load_manifest(EVAL_DATA / "demo_docs", app):
            print(f"  ✓ {r.title} ({r.doc_type}{', encrypted' if r.sensitive else ''})")


def _ask_passphrase() -> None:
    """Ask once for the vault passphrase if it isn't set (needed to store or open personal files)."""
    if os.environ.get("QUYCHENEU_PASSPHRASE") or not sys.stdin.isatty():
        return
    pw = getpass.getpass("Vault passphrase (protects your personal documents; Enter to skip): ")
    if pw:
        os.environ["QUYCHENEU_PASSPHRASE"] = pw
    else:
        print("No passphrase: you can still use notes and books, but personal documents stay locked.")


def _choose_llm(quiet: bool = False) -> None:
    """Use the local Ollama model if it is ready, otherwise fall back to offline mode with a clear note."""
    s = Settings()
    if s.llm_backend != "ollama":
        return
    ok, msg = ollama_status(s.llm_model, s.ollama_url)
    if ok:
        if not quiet:
            print(f"🧠 {msg}")
        return
    os.environ["QUYCHENEU_LLM"] = "extractive"
    print(f"⚠️  {msg}\n   Using offline mode: answers quote your documents directly instead of using an LLM.")


def _files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    return out


def _app(args: argparse.Namespace):
    if getattr(args, "demo", False):
        _use_demo()
    from quycheneu.app import build_app

    app = build_app()
    if not app.db.list_documents() and (DEMO_DIR / "quycheneu.db").exists():
        app.db.close()
        _use_demo()
        app = build_app()
    return app


# ---- commands ------------------------------------------------------------------------------
def _start_public_tunnel(port: int) -> subprocess.Popen | None:
    """Start a free public HTTPS tunnel (prefers cloudflared, falls back to built-in SSH localhost.run)."""
    import re
    import shutil
    import threading

    url_re = re.compile(r"(https://[a-zA-Z0-9.-]+\.(?:trycloudflare\.com|lhr\.life|serveo\.net))")
    cf = shutil.which("cloudflared")
    if cf:
        cmd = [cf, "tunnel", "--url", f"http://127.0.0.1:{port}"]
        provider = "Cloudflare Quick Tunnel"
    else:
        ssh = shutil.which("ssh")
        if not ssh:
            print("⚠️  Không tìm thấy `cloudflared` hoặc `ssh` để tạo link HTTPS công khai.")
            return None
        null_dev = "NUL" if os.name == "nt" else "/dev/null"
        cmd = [
            ssh, "-T",
            "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={null_dev}",
            "-o", "ServerAliveInterval=30",
            "-o", "ExitOnForwardFailure=yes",
            "-R", f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ]
        provider = "localhost.run (SSH HTTPS Tunnel)"

    print(f"🌐 Đang khởi tạo đường link HTTPS công khai qua {provider} ...")
    sys.stdout.flush()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    def _watch() -> None:
        announced = False
        assert proc.stdout is not None
        for line in proc.stdout:
            m = url_re.search(line)
            if m and not announced:
                announced = True
                pub_url = m.group(1)
                print(
                    "\n"
                    "╔══════════════════════════════════════════════════════════════════╗\n"
                    f"║  🔗 LINK HTTPS CÔNG KHAI GỬI CHO BẠN BÈ TEST:                    ║\n"
                    f"║     {pub_url:<59} ║\n"
                    "║  (Link hoạt động miễn là cửa sổ terminal này còn mở)             ║\n"
                    "╚══════════════════════════════════════════════════════════════════╝\n"
                )
                sys.stdout.flush()

    threading.Thread(target=_watch, daemon=True).start()
    return proc


def cmd_web(args: argparse.Namespace) -> int:
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("uvicorn") is None:
        print("FastAPI/Uvicorn is not installed. Run:  pip install -e \".[web]\"")
        return 1
    use_demo = bool(args.demo)
    if not use_demo:
        from quycheneu.app import build_app

        app = build_app()
        empty = not app.db.list_documents()
        app.db.close()
        if empty:
            use_demo = True
        else:
            _ask_passphrase()
    if use_demo:
        _use_demo()
    _choose_llm()

    import threading
    import webbrowser
    import uvicorn

    from quycheneu.web import create_app

    fastapi_app = create_app(demo=use_demo)
    url = f"http://{args.host}:{args.port}"
    print(f"\n✨ Cổng Web Học vụ NEU (Sinh viên + Admin) đang chạy tại {url}")
    print(f"   • Sinh viên: Hỏi đáp & Hướng dẫn sử dụng (mặc định)")
    print(f"   • Quản trị viên (Admin): Nhấn nút '🔐 Quản trị viên' góc trên phải (mật khẩu: {Settings().admin_password})")
    print("   Nhấn Ctrl+C để dừng.\n")
    sys.stdout.flush()
    tunnel_proc = _start_public_tunnel(args.port) if getattr(args, "share", False) else None
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="warning")
    except KeyboardInterrupt:
        return 0
    finally:
        if tunnel_proc is not None:
            try:
                tunnel_proc.terminate()
            except Exception:
                pass
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    if importlib.util.find_spec("chainlit") is None:
        print("The chat UI isn't installed. Run:  pip install -e \".[ui]\"")
        return 1
    if args.demo:
        _use_demo()
    else:
        from quycheneu.app import build_app

        app = build_app()
        empty = not app.db.list_documents()
        app.db.close()
        if empty:
            _use_demo()
        else:
            _ask_passphrase()
    _choose_llm()
    env = dict(os.environ, CHAINLIT_APP_ROOT=str(UI_DIR))
    cmd = [sys.executable, "-m", "chainlit", "run", str(UI_DIR / "chainlit_app.py"), "--port", str(args.port)]
    if args.no_browser:
        cmd.append("--headless")
    where = "bộ dữ liệu Quy chế Học vụ NEU (--demo)" if args.demo else f"dữ liệu tại {Settings().data_dir}"
    print(f"\n✨ Học vụ NEU đang khởi động với {where}.\n   Mở http://localhost:{args.port} "
          "nếu trình duyệt không tự mở. Nhấn Ctrl+C để dừng.\n")
    sys.stdout.flush()
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 0


def cmd_add(args: argparse.Namespace) -> int:
    from quycheneu.app import build_app
    from quycheneu.demo import register_in_manifest
    from quycheneu.ingest import ingest_file

    if getattr(args, "demo", False):
        _use_demo()
    else:
        _ask_passphrase()
    app = build_app()
    demo_docs_dir = EVAL_DATA / "demo_docs"
    for f in _files(args.paths):
        try:
            r = ingest_file(f, app.db, app.vault, course=args.course or ("Quy chế" if args.demo else None),
                            semester=args.semester, kind=args.kind,
                            session_id=getattr(args, "session", None))
            if getattr(args, "demo", False) and not r.duplicate:
                register_in_manifest(f, demo_docs_dir, course=args.course,
                                     semester=args.semester, kind=args.kind)
        except (UnsupportedFileError, VaultLockedError, FileNotFoundError) as exc:
            print(f"✗ {f}: {exc}")
            continue
        state = "already added" if r.duplicate else (
            f"{r.doc_type}, {r.kind}{', encrypted' if r.sensitive else ''}, {r.chunks} chunks, {r.facts} facts")
        print(f"✓ {r.title}: {state}")
    next_cmd = "quycheneu ui --demo  (hoặc: quycheneu eval)" if getattr(args, "demo", False) else "quycheneu ui"
    print(f"\nStored in {app.settings.data_dir}. Next: {next_cmd}")
    return 0


def print_answer(answer, show_trace: bool) -> None:
    badge = {"S1": "⚡ System 1 (fast)", "S2": "🧠 System 2 (agent)", "BLOCKED": "🛡 blocked",
             "PLAIN": "plain RAG"}[answer.path]
    if answer.resolved_question:
        print(f"\n🔗 Nối ngữ cảnh: {answer.resolved_question}")
    print(f"\n{answer.text}\n")
    if answer.citations:
        print("Sources: " + "; ".join(answer.citations))
    if answer.version_note:
        print(f"\n{answer.version_note}\n")
    print(f"[{badge} · intent={answer.intent} · confidence={answer.confidence:.2f} · "
          f"LLM calls={answer.llm_calls} · {answer.latency_ms:.0f} ms · trace {answer.trace_id[:12]}]")
    if show_trace:
        print("\nTrace:")
        for step in answer.trace:
            print(f"  {step.name:<20} {step.ms:7.1f} ms  {step.detail}")


def cmd_ask(args: argparse.Namespace) -> int:
    if args.demo:
        _use_demo()
    _choose_llm(quiet=True)
    app = _app(argparse.Namespace())
    session_id = None if getattr(args, "no_memory", False) else getattr(args, "session", "cli")
    try:
        answer = app.orchestrator.handle(" ".join(args.question), mode=args.mode,
                                         guardrails=not args.no_guardrails, session_id=session_id)
    except LLMUnavailableError as exc:
        print(f"✗ {exc}")
        return 1
    print_answer(answer, args.trace)
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    app = _app(args)
    if args.clear:
        target = None if args.all else args.session
        app.orchestrator.clear_memory(target)
        print(f"✓ Đã xóa bộ nhớ hội thoại ({'tất cả phiên' if target is None else f'phiên {target!r}'}).")
        return 0
    turns = app.db.load_memory_turns(args.session, limit=app.settings.memory_turns)
    if not turns:
        print(f"Bộ nhớ hội thoại (phiên '{args.session}') đang trống.")
        return 0
    print(f"Bộ nhớ hội thoại · phiên '{args.session}' ({len(turns)} lượt gần nhất):")
    for i, t in enumerate(turns, 1):
        resolved = f"  → {t.resolved_question}" if t.resolved_question != t.question else ""
        print(f"  #{i} [{t.path}/{t.intent}] Hỏi: {t.question}{resolved}")
        print(f"     Đáp: {t.answer[:140]}{'...' if len(t.answer) > 140 else ''}")
    return 0


def cmd_docs(args: argparse.Namespace) -> int:
    session_id = getattr(args, "session", None)
    include_inactive = getattr(args, "all", False)
    for d in _app(args).db.list_documents(session_id=session_id, include_inactive=include_inactive):
        lock = "🔒" if d["sensitive"] else "🌐"
        v_status = d["validity_status"] or "active"
        c_from, c_to = d["cohort_from"], d["cohort_to"]
        cohort_str = f"K{c_from}-K{c_to}" if (c_from and c_to and c_to < 90) else (f"K{c_from}+" if c_from else "All")
        num_str = d["doc_number"] or "–"
        rel = f" ({d['relation_type']} {d['related_doc']})" if d["relation_type"] and d["related_doc"] else ""
        status = " [INACTIVE]" if not d["active"] else (f" [session:{d['session_id'][:8]}]" if d["session_id"] else "")
        print(f"{d['id']:>3} {lock} {num_str:<18} {v_status:<13} {cohort_str:<8} {d['effective_date'] or '–':<11} "
              f"{d['title'][:36]:<36}{rel}{status}")
    return 0


def cmd_contacts(args: argparse.Namespace) -> int:
    from quycheneu.guardrails.pii import default_contacts_path, load_official_contacts

    path = default_contacts_path()
    contacts = load_official_contacts(path)
    print(f"Danh mục liên hệ công vụ chính thức ({len(contacts)} đơn vị · nguồn file: {path}):")
    for c in contacts:
        emails = ", ".join(c.emails) or "–"
        phones = ", ".join(c.phones) or "–"
        web = f" | Web: {c.website}" if c.website else ""
        addr = f"\n    Địa chỉ: {c.address}" if c.address else ""
        print(f"  • {c.unit}\n    Email: {emails} | ĐT: {phones}{web}{addr}\n    Nguồn: {c.source} (cập nhật: {c.updated_at})")
    return 0


def cmd_library(args: argparse.Namespace) -> int:
    from quycheneu.library import build_tree, render_tree

    rows = _app(args).db.library_tree()
    print(render_tree(build_tree(rows), show_topics=not args.no_topics) if rows else
          'Thư viện tài liệu đang trống. Nạp tài liệu bằng: quycheneu add <thư_mục> --course "Quy chế"')
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    from quycheneu.graph import KnowledgeGraph

    g = KnowledgeGraph(_app(args).db)
    if args.rebuild or not g.counts():
        g.rebuild()
    if not args.entity:
        counts = g.counts()
        print("Đồ thị tri thức Học vụ NEU: " + ", ".join(f"{n} {t}" for t, n in counts.items()))
        for type_ in ("Regulation", "Cohort", "Concept", "Course", "Project", "Certification", "Skill"):
            if counts.get(type_):
                names = g.names(type_)
                preview = ", ".join(names[:12]) + (f" ... (+{len(names) - 12})" if len(names) > 12 else "")
                print(f"  {type_} ({len(names)}): {preview}")
        print('\nXem quan hệ một thực thể: quycheneu graph "712/QĐ-ĐHKTQD"')
        return 0
    rows = g.neighbors(args.entity)
    if not rows:
        print(f"Không tìm thấy thực thể '{args.entity}' trong đồ thị. Thử: quycheneu graph")
        return 1
    for direction, rel, other, ref in rows:
        arrow = f"–{rel}→" if direction == "out" else f"←{rel}–"
        print(f"  {args.entity} {arrow} {other}   ({ref})")
    return 0


def cmd_facts(args: argparse.Namespace) -> int:
    for f in _app(args).db.all_facts():
        print(f"{f.attribute:<36} {f.value:<40} ({f.doc_title} p.{f.page})")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    import datetime as dt

    for row in _app(args).db.audit_log(args.limit):
        ts = dt.datetime.fromtimestamp(row["ts"], tz=dt.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{ts}  {row['action']:<8} {row['detail']}")
    return 0


def cmd_traces(args: argparse.Namespace) -> int:
    import datetime as dt

    rows = _app(args).db.recent_traces(args.limit)
    if not rows:
        print("No traces yet. Ask something first: quycheneu ask \"...\"")
    for r in rows:
        ts = dt.datetime.fromtimestamp(r["ts"], tz=dt.timezone.utc).astimezone().strftime("%m-%d %H:%M")
        print(f"{r['trace_id'][:12]}  {ts}  {r['path']:<7} {r['intent']:<11} {r['latency_ms']:>8.0f} ms  "
              f"{r['question'][:60]}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    import json

    r = _app(args).db.get_trace(args.trace_id)
    if r is None:
        print(f"No single trace matches '{args.trace_id}'. See: quycheneu traces")
        return 1
    print(f"Trace {r['trace_id']}\nQuestion: {r['question']}\nPath: {r['path']} · intent {r['intent']} · "
          f"confidence {r['confidence']:.2f} · {r['latency_ms']:.0f} ms · LLM calls {r['llm_calls']} · "
          f"tokens {r['llm_tokens']}\n")
    for s in json.loads(r["steps"]):
        print(f"  {s['name']:<20} {s['ms']:8.1f} ms  {s['detail']}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    if args.reset and DEMO_DIR.exists():
        import shutil

        try:
            shutil.rmtree(DEMO_DIR)
            print(f"Removed the old demo library at {DEMO_DIR}.")
        except PermissionError:
            # Windows holds a file lock if Chainlit UI is open: clear tables in-place safely.
            from quycheneu.app import build_app

            app = build_app(Settings(data_dir=DEMO_DIR, passphrase=DEMO_PASSPHRASE))
            app.db.conn.execute("DELETE FROM documents")
            app.db.conn.execute("DELETE FROM memory_turns")
            app.db.conn.execute("DELETE FROM traces")
            app.db.conn.commit()
            app.db.close()
            print(f"Cleared the old demo library tables in-place at {DEMO_DIR}.")
    _use_demo()
    print('\nDữ liệu mẫu Học vụ NEU đã sẵn sàng. Tiếp theo:\n'
          '  quycheneu ui --demo\n'
          '  quycheneu ask --demo "Một tín chỉ yêu cầu tối thiểu bao nhiêu giờ giảng lý thuyết?" --trace')
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from quycheneu.evaluation import error_analysis_markdown, run_eval, to_markdown

    _choose_llm()
    try:
        results = run_eval(
            Path(args.data),
            Settings(),
            systems=args.systems,
            out_dir=Path(args.out),
            use_judge=args.judge,
            judge_model=args.judge_model,
            judge_backend=args.judge_backend,
            include_multiturn=not args.no_multiturn,
            reuse_demo=args.reuse_demo,
        )
    except LLMUnavailableError as exc:
        print(f"✗ {exc}")
        return 1
    print(to_markdown(results))
    print(error_analysis_markdown(results))
    print(f"Saved to {args.out}/ (summary.md, summary.json, details.jsonl)")
    return 0


def cmd_train_router(args: argparse.Namespace) -> int:
    from quycheneu.decision.learned import EmbeddingRouter, default_model_path, training_data

    questions, labels = training_data(Path(args.data))
    print(f"Training the embedding router on {len(questions)} labelled questions ({args.model}) ...")
    router = EmbeddingRouter(model=args.model).fit(questions, labels)
    path = router.save(default_model_path())
    print(f"✓ Saved to {path} (temperature {router.temperature}). Use it with: export QUYCHENEU_S1_ENGINE=cascade")
    return 0


def cmd_index_vectors(args: argparse.Namespace) -> int:
    if args.model:
        os.environ["QUYCHENEU_EMBED_MODEL"] = args.model
    app = _app(args)
    try:
        if not app.db.vector_index.is_available():
            print('Chưa cài đặt model vector cục bộ. Chạy:  pip install -e ".[ml]"')
            return 1
        print(f"Đang lập chỉ mục vector ({app.db.vector_index.model}) cho Hybrid Search (BM25 + Dense + RRF) ...")
        added = app.db.build_vector_index(batch_size=args.batch_size)
        total = app.db.vector_index.indexed_count()
        print(f"✓ Đã mã hóa thêm {added} chunk (tổng {total} vector trong chunk_embeddings).")
        print("  Hybrid Search sẽ tự động kích hoạt khi truy vấn (QUYCHENEU_HYBRID_SEARCH=auto|on).")
        return 0
    finally:
        app.db.close()


def cmd_experiment(args: argparse.Namespace) -> int:
    from quycheneu.research.experiments import load_config, run_experiment

    configs = sorted((REPO_ROOT / "experiments" / "configs").glob("*.json"))
    if args.action == "list":
        if not configs:
            print(f"Chưa có file cấu hình thí nghiệm trong {REPO_ROOT / 'experiments' / 'configs'}.")
            return 0
        for c in configs:
            cfg = load_config(c)
            print(f"{c.name:<34} {cfg['type']:<20} {', '.join(cfg['research_questions']):<10} "
                  f"{cfg['settings'].get('llm_backend', 'ollama')}")
        return 0
    if not args.config:
        print("Give a config, e.g.:  quycheneu experiment run experiments/configs/tau_sweep_offline.json")
        return 1
    path = Path(args.config)
    if not path.exists():
        path = REPO_ROOT / "experiments" / "configs" / args.config
    cfg = load_config(path)
    if cfg["settings"].get("llm_backend", Settings().llm_backend) == "ollama":
        s = Settings()
        ok, msg = ollama_status(cfg["settings"].get("llm_model", s.llm_model), s.ollama_url)
        if not ok:
            print(f"✗ {msg}\n  This experiment needs the local model. Use an *_offline.json config instead.")
            return 1
    print(f"Running '{cfg['name']}' ({cfg['type']}, {', '.join(cfg['research_questions'])}) ...")
    try:
        run_dir = run_experiment(path)
    except LLMUnavailableError as exc:
        print(f"✗ {exc}")
        return 1
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"Saved to {run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quycheneu", description="Học vụ NEU: trợ lý tra cứu học vụ cục bộ.",
        epilog="New here? Run:  quycheneu ui --demo")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    demo_flag = argparse.ArgumentParser(add_help=False)
    demo_flag.add_argument("--demo", action="store_true", help="dùng bộ dữ liệu mẫu 76 văn bản Quy chế Học vụ NEU")

    p = sub.add_parser("web", parents=[demo_flag], help="mở Cổng Web Học vụ NEU đầy đủ (Sinh viên + Admin Dashboard)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="không tự động mở cửa sổ trình duyệt")
    p.add_argument("--share", action="store_true", help="tạo link HTTPS công khai gửi cho bạn bè test (Cloudflare / localhost.run)")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("ui", parents=[demo_flag], help="mở giao diện web chat Chainlit Học vụ NEU trên trình duyệt")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="không tự động mở cửa sổ trình duyệt")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("add", aliases=["ingest"], parents=[demo_flag], help="nạp file hoặc thư mục tài liệu")
    p.add_argument("paths", nargs="+")
    p.add_argument("--course", help='nhóm/chuyên mục tài liệu, VD: "Quy chế"')
    p.add_argument("--semester", type=int, help="semester number (auto-detected from paths like sem5/)")
    p.add_argument("--kind", choices=["library", "personal"],
                   help="library = quy chế chung Admin (công khai), personal = tài liệu cá nhân theo phiên")
    p.add_argument("--session", help="session id to isolate personal documents (deactivated when session ends)")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("ask", parents=[demo_flag], help="ask a question in the terminal")
    p.add_argument("question", nargs="+")
    p.add_argument("--trace", action="store_true", help="show every System 1 / System 2 step")
    p.add_argument("--session", default="cli", help="conversation memory session id (default: cli)")
    p.add_argument("--no-memory", action="store_true", help="disable conversation memory for this question")
    p.add_argument("--mode", choices=["ours", "agent", "plain"], default="ours", help=argparse.SUPPRESS)
    p.add_argument("--no-guardrails", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("memory", parents=[demo_flag], help="inspect or clear conversation memory")
    p.add_argument("--session", default="cli", help="session id (default: cli)")
    p.add_argument("--clear", action="store_true", help="clear conversation memory for this session")
    p.add_argument("--all", action="store_true", help="with --clear, clear all sessions")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("docs", parents=[demo_flag], help="list your documents")
    p.add_argument("--session", help="include active personal documents for this session")
    p.add_argument("--all", action="store_true", help="include deactivated personal documents from ended sessions")
    p.set_defaults(func=cmd_docs)
    sub.add_parser("contacts", parents=[demo_flag],
                   help="list official unit contact directory (whitelisted public contacts)"
                   ).set_defaults(func=cmd_contacts)
    p = sub.add_parser("graph", parents=[demo_flag], help="đồ thị tri thức: quy chế, khóa áp dụng, chuyên đề")
    p.add_argument("entity", nargs="?", help='xem liên kết của một thực thể, VD: "712/QĐ-ĐHKTQD"')
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=cmd_graph)
    p = sub.add_parser("library", parents=[demo_flag], help="your library: semester → course → topics")
    p.add_argument("--no-topics", action="store_true")
    p.set_defaults(func=cmd_library)
    sub.add_parser("facts", parents=[demo_flag], help="list facts used for fast answers"
                   ).set_defaults(func=cmd_facts)
    p = sub.add_parser("audit", parents=[demo_flag], help="show what quycheneu did (audit log)")
    p.add_argument("--limit", type=int, default=30)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("traces", parents=[demo_flag], help="list recent answers with their trace ids")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_traces)
    p = sub.add_parser("trace", parents=[demo_flag], help="show every step of one answer")
    p.add_argument("trace_id", help="trace id (or its first characters)")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("demo", help="nạp bộ dữ liệu mẫu 76 văn bản Quy chế Học vụ NEU")
    p.add_argument("--reset", action="store_true", help="xóa và tạo lại thư viện mẫu từ đầu")
    p.set_defaults(func=cmd_demo)

    from quycheneu.storage.vectors import DEFAULT_EMBED_MODEL

    p = sub.add_parser("index-vectors", parents=[demo_flag],
                       help="tạo chỉ mục dense vector tiếng Việt cho Hybrid Search (cần gói ml)")
    p.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="sentence-transformers embedding model")
    p.add_argument("--batch-size", type=int, default=32, help="batch size khi mã hóa chunk")
    p.set_defaults(func=cmd_index_vectors)

    p = sub.add_parser("train-router", help="train the learned System-1 router (needs the ml extra)")
    p.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="sentence-transformers model")
    p.add_argument("--data", default=str(EVAL_DATA))
    p.set_defaults(func=cmd_train_router)

    p = sub.add_parser("experiment", help="run a reproducible research experiment")
    p.add_argument("action", choices=["list", "run"])
    p.add_argument("config", nargs="?", help="path or file name in experiments/configs/")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("eval", help="run the evaluation (baselines vs quycheneu)")
    p.add_argument("--data", default=str(EVAL_DATA))
    p.add_argument("--out", default="evals/results")
    p.add_argument("--systems", nargs="*", help="subset of: plain_rag s2_only s1_s2_ours ours_no_guards")
    p.add_argument("--judge", action="store_true", help="enable independent LLM-as-a-Judge semantic scoring")
    p.add_argument("--judge-backend", choices=["auto", "groq", "gemini", "ollama"], default="auto",
                   help="judge provider: auto (prefers Groq/Gemini if API key set, else Ollama), groq, gemini, or ollama")
    p.add_argument("--judge-model", help="model name for the semantic judge (defaults to provider default)")
    p.add_argument("--no-multiturn", action="store_true", help="skip multiturn.jsonl Short-term Memory eval")
    p.add_argument("--reuse-demo", action="store_true", help="evaluate directly on existing .quycheneu/demo DB")
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
