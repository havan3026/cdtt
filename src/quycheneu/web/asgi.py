"""ASGI entry point for 24/7 cloud deployment (Render, Hugging Face Spaces, Docker, Railway).

Run locally or in Docker:
    uvicorn quycheneu.web.asgi:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import os

from quycheneu.web.server import create_app

_use_demo = os.environ.get("QUYCHENEU_DEMO", "1").strip().lower() not in ("0", "false", "no")
app = create_app(demo=_use_demo, defer_init=True)
