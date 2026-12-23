"""Claim cleaning, feature extraction, and URL and date helpers."""
import json, re
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

from .config import STOPWORDS

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def clean_claim_text(claim: str) -> str:
    text = normalize_ws(claim)
    text = re.sub(r"[“”]", '"', text)
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"\bpls\b|\bplease\b|\bgive me\b", "", text, flags=re.IGNORECASE)
    text = normalize_ws(text)
    return text

def extract_named_entities(text: str) -> list[str]:
    # Heuristic NER for prototype: proper nouns / acronyms / years.
    ents = set()
    for m in re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}|[A-Z]{2,}(?:\s+[A-Z]{2,})*)\b", text):
        if len(m) >= 3:
            ents.add(normalize_ws(m))
    for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text):
        ents.add(y)
    return sorted(ents)[:12]

def extract_noun_phrases(text: str) -> list[str]:
    tokens = [t for t in re.findall(r"\b[a-zA-Z][a-zA-Z0-9'-]{2,}\b", text.lower()) if t not in STOPWORDS]
    phrases = []
    for n in (2, 3):
        for i in range(0, max(0, len(tokens) - n + 1)):
            chunk = tokens[i:i+n]
            if any(len(x) > 4 for x in chunk):
                phrases.append(" ".join(chunk))
    # Keep unique by order.
    seen = set()
    out = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:12]

def claim_features(claim: str) -> dict:
    cleaned = clean_claim_text(claim)
    return {
        "cleaned_claim": cleaned,
        "named_entities": extract_named_entities(cleaned),
        "noun_phrases": extract_noun_phrases(cleaned),
    }

def canonicalize_url(url: str) -> str:
    try:
        p = urlparse(url)
        scheme = p.scheme.lower() if p.scheme else "https"
        host = (p.netloc or "").lower()
        host = re.sub(r"^www\.", "", host)
        path = re.sub(r"/+", "/", p.path or "/")
        path = path.rstrip("/") or "/"
        return f"{scheme}://{host}{path}"
    except Exception:
        return url

def domain_of(url: str) -> str:
    try:
        host = (urlparse(url).netloc or "").lower()
        return re.sub(r"^www\.", "", host)
    except Exception:
        return ""

def timestamp_to_date(ts: str) -> str:
    if not ts or ts.startswith("9999"):
        return "unknown"
    try:
        return datetime.strptime(ts[:8], "%Y%m%d").strftime("%Y-%m-%d")
    except Exception:
        return "unknown"

def time_prior(timestamp: str) -> float:
    if not timestamp or timestamp.startswith("9999"):
        return 0.35
    try:
        y = int(timestamp[:4])
        now_y = datetime.utcnow().year
        age = max(0, now_y - y)
        return min(1.0, 0.35 + (age / 30.0))
    except Exception:
        return 0.4

def parse_llm_json_object(raw: str) -> Optional[dict]:
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    body = match.group().strip()
    try:
        return json.loads(body)
    except Exception:
        # Light cleanup for common invalid JSON emissions.
        body2 = body.replace("'", '"')
        body2 = re.sub(r",\s*([}\]])", r"\1", body2)
        try:
            return json.loads(body2)
        except Exception:
            return None
