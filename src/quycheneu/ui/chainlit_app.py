"""Giao diện web chat Học vụ NEU (Chainlit): hiển thị trực quan từng bước suy luận của Hệ thống 1 và Hệ thống 2.

Chạy:  quycheneu ui --demo
"""

from __future__ import annotations

from pathlib import Path

import chainlit as cl

from quycheneu.app import build_app
from quycheneu.ingest import ingest_file
from quycheneu.llm import LLMUnavailableError
from quycheneu.memory import ConversationMemory

BADGES = {
    "S1": "⚡ **Hệ thống 1** (phản hồi nhanh, không gọi LLM)",
    "S2": "🧠 **Hệ thống 2** (Agent tra cứu & suy luận)",
    "BLOCKED": "🛡 **Đã chặn bảo mật**",
    "PLAIN": "Plain RAG",
}

_app = None


def get_app():
    global _app
    if _app is None:
        app = build_app()
        if not app.db.list_documents():
            app.db.close()
            from quycheneu.cli import _use_demo

            _use_demo()
            app = build_app()
        _app = app
    return _app


@cl.on_chat_start
async def start() -> None:
    app = get_app()
    session_id = cl.user_session.get("id") or "web"
    cl.user_session.set(
        "memory",
        ConversationMemory(max_turns=app.settings.memory_turns, session_id=session_id, db=app.db),
    )
    docs = app.db.list_documents()
    offline = (
        "\n\n> Chế độ offline: chưa tìm thấy mô hình AI cục bộ nên câu trả lời được trích trực tiếp từ tài liệu. "
        "Để có câu trả lời tổng hợp đầy đủ, hãy cài [Ollama](https://ollama.com) và tải mô hình `qwen2.5:3b`."
        if app.settings.llm_backend == "extractive" else "")
    hint = "" if docs else "\n\nBạn chưa thêm tài liệu nào. Hãy mở terminal và chạy `quycheneu add <thư mục>`."
    await cl.Message(
        content=f"Xin chào! Tôi là trợ lý **Học vụ NEU**, hiện đang quản lý **{len(docs)} văn bản quy chế & tài liệu**. "
                "Bạn có thể tra cứu về quy chế đào tạo, chuẩn đầu ra, học bổng, lịch thi, chương trình học, ...\n\n"
                "Gợi ý câu hỏi: *Một tín chỉ yêu cầu tối thiểu bao nhiêu giờ giảng lý thuyết?* · "
                "*Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?* · "
                f"*Học phần tương đương và học phần thay thế khác nhau như thế nào?*{hint}{offline}"
    ).send()


@cl.on_chat_end
async def end() -> None:
    """Khi người dùng đóng phiên / thoát khỏi hệ thống: tự động vô hiệu hóa tài liệu cá nhân của phiên."""
    session_id = cl.user_session.get("id")
    if session_id:
        await cl.make_async(get_app().orchestrator.end_session)(session_id)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    app = get_app()
    session_id = cl.user_session.get("id") or "web"
    memory: ConversationMemory | None = cl.user_session.get("memory")
    if memory is None:
        memory = ConversationMemory(max_turns=app.settings.memory_turns, session_id=session_id, db=app.db)
        cl.user_session.set("memory", memory)

    # Nếu sinh viên đính kèm tài liệu cá nhân trong phiên chat: mã hóa Vault và cô lập theo session_id
    if message.elements:
        uploaded_notes = []
        for el in message.elements:
            el_path = getattr(el, "path", None)
            if el_path and Path(el_path).exists():
                el_name = getattr(el, "name", None) or Path(el_path).name
                doc_title = Path(el_name).stem
                try:
                    r = await cl.make_async(ingest_file)(
                        Path(el_path), app.db, app.vault,
                        kind="personal", session_id=session_id, title=doc_title,
                    )
                    uploaded_notes.append(f"🔒 **{r.title}** ({r.chunks} đoạn, mã hóa theo phiên `{session_id[:8]}`)")
                except Exception as exc:
                    uploaded_notes.append(f"⚠️ Không nạp được `{el_name}`: {exc}")
        if uploaded_notes:
            await cl.Message(
                content="Đã nạp tài liệu cá nhân cho phiên hiện tại (sẽ tự động vô hiệu hóa khi bạn thoát phiên):\n- "
                        + "\n- ".join(uploaded_notes)
            ).send()

    text_in = (message.content or "").strip()
    if not text_in:
        return
    if text_in.lower() in {"/clear", "/reset", "/logout", "xóa bộ nhớ", "làm mới hội thoại"}:
        deactivated = await cl.make_async(app.orchestrator.end_session)(session_id)
        memory.clear()
        extra = f" và vô hiệu hóa **{deactivated} tài liệu cá nhân** của phiên" if deactivated else ""
        await cl.Message(content=f"🧹 Đã xóa bộ nhớ hội thoại{extra}.").send()
        return

    try:
        answer = await cl.make_async(app.orchestrator.handle)(text_in, memory=memory, session_id=session_id)
    except LLMUnavailableError as exc:
        await cl.Message(content=f"⚠️ {exc}").send()
        return

    path_label = {
        "S1": "Hệ thống 1",
        "S2": "Hệ thống 1 → Hệ thống 2",
        "BLOCKED": "Chốt chặn bảo mật Hệ thống 1",
        "PLAIN": "Plain RAG",
    }[answer.path]
    n = len(answer.trace)
    async with cl.Step(name=f"Quá trình xử lý · {path_label} · {n} bước", type="tool") as s:
        rows = "\n".join(f"| `{st.name}` | {st.detail.replace('|', '/')} | {st.ms:.0f} |" for st in answer.trace)
        s.output = f"| Bước xử lý | Quyết định / Chi tiết | Thời gian (ms) |\n|---|---|---|\n{rows}"

    meta = (f"{BADGES[answer.path]} · ý định `{answer.intent}` · độ tin cậy {answer.confidence:.2f} · "
            f"gọi LLM {answer.llm_calls} lần · {answer.latency_ms:.0f} ms · mã vết `{answer.trace_id[:12]}`")
    context_note = (
        f"> 🔗 *Đã nối ngữ cảnh hội thoại:* **{answer.resolved_question}**\n\n"
        if answer.resolved_question else ""
    )
    ver_note = f"\n\n{answer.version_note}" if answer.version_note else ""
    sources = f"\n\n**Nguồn trích dẫn:** {'; '.join(answer.citations)}" if answer.citations else ""
    elements = [cl.File(name=Path(answer.attachment).name, path=answer.attachment)] \
        if answer.attachment and answer.path == "S1" and Path(answer.attachment).exists() else []
    await cl.Message(content=f"{context_note}{answer.text}{sources}{ver_note}\n\n---\n{meta}", elements=elements).send()
