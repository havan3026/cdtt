"""Giao diện web chat Học vụ NEU (Chainlit): hiển thị trực quan từng bước suy luận của Hệ thống 1 và Hệ thống 2.

Chạy:  quycheneu ui --demo
"""

from __future__ import annotations

import chainlit as cl

from quycheneu.app import build_app
from quycheneu.llm import LLMUnavailableError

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
        _app = build_app()
    return _app


@cl.on_chat_start
async def start() -> None:
    app = get_app()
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


@cl.on_message
async def on_message(message: cl.Message) -> None:
    try:
        answer = await cl.make_async(get_app().orchestrator.handle)(message.content)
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
    sources = f"\n\n**Nguồn trích dẫn:** {'; '.join(answer.citations)}" if answer.citations else ""
    elements = [cl.File(name=answer.attachment.split("/")[-1], path=answer.attachment)] \
        if answer.attachment and answer.path == "S1" and "exports" in answer.attachment else []
    await cl.Message(content=f"{answer.text}{sources}\n\n---\n{meta}", elements=elements).send()
