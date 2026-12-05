"""Settings, read from `.env` and environment variables (prefix QUYCHENEU_) with safe local defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


def load_dotenv(path: Path | None = None, *, override: bool = False) -> None:
    """Load simple KEY=VALUE lines from `.env` into `os.environ`."""
    target = path or ENV_FILE
    if not target.exists():
        return
    try:
        for raw in target.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            quoted = re.fullmatch(r"""(["'])(.*?)\1\s*(?:#.*)?""", val)
            val = quoted[2] if quoted else re.split(r"\s+#", val, maxsplit=1)[0].rstrip()
            if val.startswith("#") and not quoted:
                val = ""
            if not key:
                continue
            if override or key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def save_env_updates(updates: dict[str, str], path: Path | None = None) -> Path:
    """Persist `KEY=VALUE` changes directly into `.env` and synchronize `os.environ`."""
    target = path or ENV_FILE
    lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    remaining = dict(updates)
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                v = remaining.pop(k)
                out.append(f"{k}={v}")
                os.environ[k] = v
                continue
        out.append(raw)
    for k, v in remaining.items():
        out.append(f"{k}={v}")
        os.environ[k] = v
    target.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    return target


load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(f"QUYCHENEU_{name}", default)


def resolve_api_key(backend: str, explicit: str = "") -> str:
    """Resolve the matching Cloud API key for `backend` without mixing Groq and Gemini keys.

    Supports both:
    - Separate provider variables: `GROQ_API_KEY` + `GEMINI_API_KEY`
    - Primary + backup style: `QUYCHENEU_API_KEY` (e.g. Groq `gsk_...`) + `GEMINI_API_KEY` (`AIza...`)
    """
    if explicit and explicit.strip():
        return explicit.strip()
    b = (backend or "").strip().lower()
    q_key = (os.environ.get("QUYCHENEU_API_KEY") or "").strip()
    groq_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip()

    if b == "groq":
        if groq_key:
            return groq_key
        if q_key and not q_key.startswith("AIza"):
            return q_key
        return ""
    if b == "gemini":
        if gemini_key:
            return gemini_key
        if q_key and not q_key.startswith("gsk_"):
            return q_key
        return ""
    return q_key or groq_key or gemini_key


HOME = REPO_ROOT / ".quycheneu"  # where your data lives by default
DEMO_DIR = HOME / "demo"         # the NEU demo regulation corpus
DEMO_PASSPHRASE = "demo"         # demo data is public regulations, so a fixed passphrase is fine


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(HOME / "data"))).expanduser())
    # LLM used by System 2: "ollama" (local), "gemini" / "groq" (free cloud API), or "extractive" (offline).
    llm_backend: str = field(default_factory=lambda: _env("LLM", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:3b"))
    llm_api_key: str = ""
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    # System 1 engine: "rules" (zero-dependency baseline). More engines are pluggable (see decision/).
    s1_engine: str = field(default_factory=lambda: _env("S1_ENGINE", "rules"))
    # Confidence threshold tau: System 1 answers alone only when p >= tau.
    tau_fast: float = field(default_factory=lambda: float(_env("TAU_FAST", "0.75")))
    # G2 grounding check. auto = combined (lexical OR embedding) if the ml extra is
    # installed, else lexical. Also: lexical | combined | embedding | nli | hybrid.
    grounding: str = field(default_factory=lambda: _env("GROUNDING", "auto"))
    # Hybrid Search: "auto" (uses dense vectors when built/available), "on" (auto-build), or "off" (dual FTS5 only).
    hybrid_search: str = field(default_factory=lambda: _env("HYBRID_SEARCH", "auto"))
    # Stage-2 Cross-Encoder Reranker: "auto" (runs when installed & vectors/ML active), "on", or "off".
    reranker: str = field(default_factory=lambda: _env("RERANKER", "auto"))
    # Multilingual Vietnamese-capable ML models (used by Hybrid Search, Reranker, G2 grounding, and learned routers)
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small"))
    rerank_model: str = field(
        default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    )
    nli_model: str = field(default_factory=lambda: _env("NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"))
    # Threshold for the rule; empty = the rule's default (lexical 0.6, embedding 0.6, nli 0.5).
    grounding_threshold: float | None = field(
        default_factory=lambda: float(_env("GROUNDING_THRESHOLD", "")) if _env("GROUNDING_THRESHOLD", "") else None)
    # trim: drop unsupported sentences, abstain only if none are left | abstain: all-or-nothing.
    grounding_policy: str = field(default_factory=lambda: _env("GROUNDING_POLICY", "trim"))
    # For the 'abstain' policy: minimum share of supported sentences.
    tau_grounding: float = field(default_factory=lambda: float(_env("TAU_GROUNDING", "0.5")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    max_agent_steps: int = field(default_factory=lambda: int(_env("MAX_AGENT_STEPS", "2")))
    memory_turns: int = field(default_factory=lambda: int(_env("MEMORY_TURNS", "5")))
    # System-2 tools chosen by System 1 per intent. False = search only (+ graph for 'connect').
    agent_tools: bool = field(default_factory=lambda: _env("AGENT_TOOLS", "1") not in ("0", "false", "no"))
    retry_abstentions: bool = field(default_factory=lambda: _env("RETRY_ABSTENTIONS", "0") not in ("0", "false", "no"))
    # Passphrase that unlocks the encrypted vault. Never commit it.
    passphrase: str | None = field(default_factory=lambda: os.environ.get("QUYCHENEU_PASSPHRASE"))
    tracing: str = field(default_factory=lambda: _env("TRACING", "off"))  # "off" | "phoenix"
    # Allow official institutional work emails (@neu.edu.vn, @moet.gov.vn) inside public regulations
    allow_work_emails: bool = field(default_factory=lambda: _env("ALLOW_WORK_EMAILS", "1") not in ("0", "false", "no"))
    # Admin portal password for the web dashboard (override via QUYCHENEU_ADMIN_PASSWORD in .env)
    admin_password: str = field(default_factory=lambda: _env("ADMIN_PASSWORD", "admin123"))

    def __post_init__(self) -> None:
        self.llm_api_key = resolve_api_key(self.llm_backend, self.llm_api_key)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "quycheneu.db"

    @property
    def vault_dir(self) -> Path:
        return self.data_dir / "vault"

    def ensure_dirs(self) -> None:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
