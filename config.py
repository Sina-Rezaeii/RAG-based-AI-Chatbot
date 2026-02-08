# config for driving rules rag
import os
from pathlib import Path
from dotenv import load_dotenv

# load .env from this folder (override so we dont use system env with placeholder)
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_env_path, override=True)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
# dont use placeholder keys
if OPENAI_API_KEY and ("your_api" in OPENAI_API_KEY.lower() or not OPENAI_API_KEY.startswith("sk-")):
    OPENAI_API_KEY = ""
EMBEDDING_MODEL = "text-embedding-3-large"
CHAT_MODEL = "gpt-4o-mini"

CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "england_driving_rules"

# chunk sizes
CHUNK_MIN_TOKENS = 300
CHUNK_MAX_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 50

DEFAULT_TOP_K = 5
MAX_TOP_K = 20

DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "data")
