"""Settings, folder locations and scoring priors."""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR.parent / "data"
DB_PATH = DATA_DIR / "cache_oss.db"
INDEX_HTML = PACKAGE_DIR / "static" / "index.html"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

HF_API = "https://api-inference.huggingface.co/models"

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "are", "was", "were", "have", "has",
    "from", "they", "their", "been", "will", "its", "not", "but", "can", "all", "more",
    "which", "would", "could", "should", "into", "about", "after", "before", "where", "when",
    "what", "who", "whom", "your", "you", "than", "then", "also", "just", "some", "such"
}

RELIABILITY_PRIOR = {
    "official": 0.95,
    "debunker": 0.9,
    "mainstream": 0.78,
    "social": 0.5,
    "unknown": 0.42,
    "fringe": 0.18,
    "satire": 0.25,
}

SOURCE_BASE_PRIOR = {
    "wayback": 0.72,
    "commoncrawl": 0.65,
    "bing_news": 0.7,
    "duckduckgo": 0.55,
    "ddg_web": 0.58,
    "reddit": 0.48,
    "twitter": 0.45,
    "archive_is": 0.62,
    "google_scholar": 0.74,
}
