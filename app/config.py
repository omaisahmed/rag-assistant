import os

API_KEY = os.getenv("LLM_API_KEY", "")
BASE_URL = os.getenv("LLM_BASE_URL") or None
CHAT_MODEL = os.getenv("CHAT_MODEL", "")
EMBED_MODEL = os.getenv("EMBED_MODEL", "")
DATA_PATH = os.getenv("DATA_PATH", "data")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
