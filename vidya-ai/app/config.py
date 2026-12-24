import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]

# Load environment variables from vidya-ai/.env if present
load_dotenv(BASE_DIR / ".env")

JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# Gemini AI configuration (Stage 4)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
GEMINI_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30.0"))

# Conversation & RAG configuration
MAX_CONVERSATION_HISTORY_MESSAGES = int(
    os.getenv("MAX_CONVERSATION_HISTORY_MESSAGES", "12")
)
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.25"))

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"


def get_jwt_secret_key() -> str:
    """
    Read the JWT signing secret from the environment.

    Fails loudly if missing so the app never runs with a hardcoded secret.
    """
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError(
            "JWT_SECRET_KEY is not configured. Set it in your environment or vidya-ai/.env."
        )
    return secret


def get_gemini_api_key() -> str:
    """
    Read the Gemini API key from the environment.

    Raises RuntimeError if missing so callers never fall back to fake keys.
    """
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set it in your environment or vidya-ai/.env."
        )
    return key


def get_cors_allowed_origins() -> list[str]:
    """
    Parse allowed CORS origins from a comma-separated environment variable.

    Wildcard '*' entries are stripped so credentials are never paired with '*'.
    """
    raw_origins = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    )
    return [
        origin.strip()
        for origin in raw_origins.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
