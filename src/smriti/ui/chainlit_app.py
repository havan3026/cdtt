"""Chainlit chat UI that shows the thinking: every System-1 decision and System-2 step appears as a step.

Run:  chainlit run src/smriti/ui/chainlit_app.py
"""

from __future__ import annotations

import chainlit as cl

from smriti.app import build_app
from smriti.llm import LLMUnavailableError

BADGES = {"S1": "⚡ **System 1** (fast, no LLM)", "S2": "🧠 **System 2** (agent)", "BLOCKED": "🛡 **Blocked**",
          "PLAIN": "Plain RAG"}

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
        "Để có câu trả lời đầy đủ, hãy cài [Ollama](https://ollama.com) và tải mô hình `qwen2.5`."
        if app.settings.llm_backend == "extractive" else "")
    hint = "" if docs else "\n\nBạn chưa thêm tài liệu nào. Hãy mở terminal và chạy `smriti add <thư mục>`."
    await cl.Message(
        content=f"Xin chào! Tôi là **Học vụ NEU**, hiện đang nắm **{len(docs)} tài liệu**. "
                "Bạn có thể hỏi về quy chế, chuẩn đầu ra, lịch thi, chương trình đào tạo, giáo trình, ...\n\n"
                "Thử hỏi: *Chuẩn đầu ra ngoại ngữ là gì?* · *Điều kiện xét tốt nghiệp?* · "
                f"*Quy định về học lại, học cải thiện*{hint}{offline}"
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    try:
        answer = await cl.make_async(get_app().orchestrator.handle)(message.content)
    except LLMUnavailableError as exc:
        await cl.Message(content=f"⚠️ {exc}").send()
        return

    path_label = {"S1": "System 1", "S2": "System 1 → System 2", "BLOCKED": "System 1 guard",
                  "PLAIN": "plain RAG"}[answer.path]
    n = len(answer.trace)
    async with cl.Step(name=f"Thinking · {path_label} · {n} step{'s' if n != 1 else ''}", type="tool") as s:
        rows = "\n".join(f"| `{st.name}` | {st.detail.replace('|', '/')} | {st.ms:.0f} |" for st in answer.trace)
        s.output = f"| Step | Decision / detail | ms |\n|---|---|---|\n{rows}"

    meta = (f"{BADGES[answer.path]} · intent `{answer.intent}` · confidence {answer.confidence:.2f} · "
            f"LLM calls {answer.llm_calls} · {answer.latency_ms:.0f} ms · trace `{answer.trace_id[:12]}`")
    sources = f"\n\n**Sources:** {'; '.join(answer.citations)}" if answer.citations else ""
    elements = [cl.File(name=answer.attachment.split("/")[-1], path=answer.attachment)] \
        if answer.attachment and answer.path == "S1" and "exports" in answer.attachment else []
    await cl.Message(content=f"{answer.text}{sources}\n\n---\n{meta}", elements=elements).send()
