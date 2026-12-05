"""Wire all modules together. The CLI, UI and evals all start here."""

from __future__ import annotations

from dataclasses import dataclass

from quycheneu.config import Settings
from quycheneu.decision import get_engine
from quycheneu.llm import get_reasoner
from quycheneu.observability import setup_tracing
from quycheneu.orchestrator import Orchestrator
from quycheneu.storage import Database
from quycheneu.vault import Vault


@dataclass
class App:
    settings: Settings
    db: Database
    vault: Vault
    orchestrator: Orchestrator


def build_app(settings: Settings | None = None) -> App:
    settings = settings or Settings()
    settings.ensure_dirs()
    setup_tracing(settings.tracing)
    db = Database(
        settings.db_path,
        hybrid_search=settings.hybrid_search,
        embed_model=settings.embed_model,
        reranker_mode=settings.reranker,
        rerank_model=settings.rerank_model,
    )
    vault = Vault(settings.vault_dir, settings.passphrase)
    orchestrator = Orchestrator(settings, db, vault, get_engine(settings.s1_engine), get_reasoner(settings))
    return App(settings, db, vault, orchestrator)
