"""Environment settings. Production refuses to start with unsafe defaults."""
import os
import secrets
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):     # jobs already run side by side
    os.environ.setdefault(_v, os.getenv("BEACON_MATH_THREADS", "2"))

ROOT = Path(__file__).resolve().parent.parent
PRODUCTION = os.getenv("BEACON_ENV", "development").lower() == "production"
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{ROOT / 'beacon.db'}"
if DATABASE_URL.startswith(("postgres://", "postgresql://")):
    DATABASE_URL = "postgresql+psycopg://" + DATABASE_URL.split("://", 1)[1]
JWT_SECRET = os.getenv("JWT_SECRET", "")
SETUP_CODE = os.getenv("SETUP_CODE", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
WORKERS = int(os.getenv("BEACON_WORKERS", "2"))
SESSION_HOURS = int(os.getenv("SESSION_HOURS", "12"))


def _text(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default          # a blank value means the default


def _whole(name: str, default: int, low: int = 1) -> int:
    v = _text(name, str(default))
    if not v.isdigit() or int(v) < low:
        raise RuntimeError(f"{name} must be a whole number of at least {low}.")
    return int(v)


# Language model. Keys are read from the environment by the adapter that needs them and are never kept here.
LLM_PROVIDER = _text("LLM_PROVIDER", "openai").lower()
LLM_MAX_TOOL_ROUNDS = _whole("LLM_MAX_TOOL_ROUNDS", 24)             # times the model may call tools and be asked again, per request
LLM_MAX_TOOL_CALLS = _whole("LLM_MAX_TOOL_CALLS", 80)               # tool calls in total, per request
LLM_TIMEOUT_SECONDS = _whole("LLM_TIMEOUT_SECONDS", 300, 5)         # each call to the provider
LLM_MAX_RETRIES = _whole("LLM_MAX_RETRIES", 2, 0)
LLM_MAX_OUTPUT_TOKENS = _whole("LLM_MAX_OUTPUT_TOKENS", 32000, 1000)      # each answer, reasoning included
GEMINI_MODEL = _text("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = _text("OPENAI_MODEL", "gpt-6.2-sol")
OPENAI_REASONING_EFFORT = _text("OPENAI_REASONING_EFFORT", "medium").lower()
ANTHROPIC_MODEL = _text("ANTHROPIC_MODEL", "claude-opus-5-6")
ANTHROPIC_EFFORT = _text("ANTHROPIC_EFFORT", "medium").lower()
AGENTS_ON = _text("BEACON_AGENTS", "on").lower() != "off"
DEMO_DIR = Path(os.getenv("DEMO_DIR", ROOT / "demo_data"))
WEB_DIR = ROOT / "web" / "dist"

if PRODUCTION:
    if len(JWT_SECRET) < 32:
        raise RuntimeError("Set JWT_SECRET to a random value of at least 32 characters.")
    if DATABASE_URL.startswith("sqlite") and not os.getenv("ALLOW_SQLITE"):
        raise RuntimeError("Set DATABASE_URL to a Postgres database (or ALLOW_SQLITE=1 if the disk is persistent).")
    if not SETUP_CODE:
        raise RuntimeError("Set SETUP_CODE. It is asked for once, when the first administrator is created.")
elif not JWT_SECRET:
    f = ROOT / ".dev_secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    JWT_SECRET = f.read_text().strip()
