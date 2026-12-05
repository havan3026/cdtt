# Cloud-ready 24/7 image for Học vụ NEU Web Portal (Render.com, Hugging Face Spaces, Railway, Docker)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    QUYCHENEU_DEMO=1 \
    QUYCHENEU_LLM=extractive \
    QUYCHENEU_ALLOW_WORK_EMAILS=1 \
    QUYCHENEU_ADMIN_PASSWORD=admin123 \
    PORT=7860

WORKDIR /app

ARG INSTALL_ML=0

COPY pyproject.toml README.md .env.example ./
COPY src ./src
COPY docs ./docs
COPY evals ./evals

RUN if [ "$INSTALL_ML" = "1" ]; then pip install --no-cache-dir -e ".[web,ml]"; else pip install --no-cache-dir -e ".[web]"; fi \
    && quycheneu demo --reset \
    && touch /app/.env \
    && chmod -R a+rwx /app/.quycheneu /app/evals /app/docs /app/.env

EXPOSE 7860

CMD ["sh", "-c", "uvicorn quycheneu.web.asgi:app --host 0.0.0.0 --port ${PORT:-7860}"]
