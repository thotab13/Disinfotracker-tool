"""Query generation, page verification and origin analysis.
Tries Ollama, then HuggingFace, then rules.
"""
import json, re

import requests

from .config import HF_API, OLLAMA_MODEL, OLLAMA_URL
from .embeddings import cosine_sim, embed, get_embedder
from .text_utils import normalize_ws, parse_llm_json_object

# ─── Ollama (local LLM) ───────────────────────────────────────────────────────
def ollama_available() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

def ollama_chat(prompt: str, system: str = "", max_tokens: int = 600) -> str:
    """Call local Ollama LLM. Returns text or raises."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.2}
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "").strip()

# ─── HuggingFace Inference API (free tier fallback, no key for public models) ──
def hf_inference(prompt: str, model: str = "mistralai/Mistral-7B-Instruct-v0.1") -> str:
    """HuggingFace free inference — rate limited but no key needed for public models."""
    try:
        r = requests.post(
            f"{HF_API}/{model}",
            json={"inputs": prompt, "parameters": {"max_new_tokens": 400, "temperature": 0.2}},
            timeout=60
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                text = data[0].get("generated_text", "")
                # Strip the prompt from the response
                if prompt in text:
                    text = text[len(prompt):].strip()
                return text
    except Exception as e:
        print(f"[HF] Error: {e}")
    return ""

# ─── Rule-based fallback (no LLM needed) ─────────────────────────────────────
DISINFO_PATTERNS = {
    "5g": {"queries": ["5G coronavirus health effects", "5G towers COVID", "5G radiation immune"], "type": "manufactured"},
    "microchip": {"queries": ["vaccine microchip tracking", "Bill Gates vaccine chip", "microchip vaccine conspiracy"], "type": "manufactured"},
    "bleach": {"queries": ["bleach cure coronavirus", "disinfectant COVID treatment", "bleach drink cure"], "type": "satire_taken_literally"},
    "climate": {"queries": ["NASA climate data fake", "climate data fabricated", "global warming hoax NASA"], "type": "manufactured"},
    "election": {"queries": ["election fraud evidence", "voter fraud machines", "stolen election"], "type": "manufactured"},
    "soros": {"queries": ["Soros funding protest", "George Soros conspiracy"], "type": "manufactured"},
    "flat earth": {"queries": ["flat earth NASA lies", "earth flat proof"], "type": "manufactured"},
    "chemtrail": {"queries": ["chemtrails poison population", "chemtrail government spray"], "type": "manufactured"},
}

def rule_based_queries(claim: str) -> list[str]:
    claim_lower = claim.lower()
    for key, val in DISINFO_PATTERNS.items():
        if key in claim_lower:
            return val["queries"]
    # Generic extraction: pull noun phrases / key terms
    words = re.findall(r'\b[A-Za-z]{4,}\b', claim)
    stopwords = {"that","this","with","have","from","they","will","been","were","their","what","said","about","which"}
    keywords = [w for w in words if w.lower() not in stopwords][:8]
    queries = []
    if len(keywords) >= 4:
        queries.append(" ".join(keywords[:4]))
        queries.append(" ".join(keywords[2:6]))
        queries.append(" ".join(keywords[:3]) + " origin")
    elif keywords:
        queries.append(" ".join(keywords))
        queries.append(" ".join(keywords) + " first report")
    return queries[:5] or ["disinformation " + claim[:50]]

def rule_based_origin(claim: str, hits: list) -> dict:
    claim_lower = claim.lower()
    origin_type = "unclear"
    for key, val in DISINFO_PATTERNS.items():
        if key in claim_lower:
            origin_type = val["type"]
            break

    sorted_hits = sorted(hits, key=lambda x: x.get("timestamp", "99999999"))
    earliest = sorted_hits[0] if sorted_hits else None

    narrative_map = {
        "manufactured": "This claim appears to have been deliberately created and spread through fringe online communities before reaching mainstream social media.",
        "satire_taken_literally": "Evidence suggests this originated as satire or parody content that was subsequently shared without the original satirical context.",
        "legitimate_distorted": "A legitimate concern or report appears to have been distorted and amplified beyond its original scope.",
        "unclear": "The origin of this claim could not be definitively determined from available archived sources."
    }

    return {
        "origin_type": origin_type,
        "earliest_known_source": earliest["url"] if earliest else "",
        "origin_date": earliest["date"] if earliest else "unknown",
        "narrative": narrative_map.get(origin_type, narrative_map["unclear"]),
        "mutation_summary": "The claim appears to have been rephrased and amplified as it spread across different platforms.",
        "confidence": "medium" if hits else "low"
    }

# ─── LLM dispatch: tries Ollama → HuggingFace → rule-based ──────────────────
def llm_decompose(claim: str) -> list[str]:
    prompt = f"""Generate 3-5 short web search queries (3-7 words each) to find the EARLIEST online mentions of this claim.
Focus on unique phrases that would appear in the original source.
Claim: "{claim}"
Respond with ONLY a JSON array. Example: ["query one", "query two", "query three"]
JSON:"""

    # Try Ollama first
    if ollama_available():
        try:
            raw = ollama_chat(prompt, system="You are a disinformation researcher. Output only valid JSON arrays.")
            raw = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r'\[.*?\]', raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            print(f"[Ollama decompose] {e}")

    # Try HuggingFace
    try:
        raw = hf_inference(prompt)
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"[HF decompose] {e}")

    # Fallback: rule-based
    return rule_based_queries(claim)

def llm_verify(claim: str, page_text: str, url: str, date: str) -> dict:
    if not page_text or len(page_text.strip()) < 50:
        return {"contains_claim": False, "relevance_score": 0,
                "version_of_claim": None, "source_type": "unrelated",
                "key_differences": "", "credibility_signals": "unknown"}

    # Embedding-based verification (always available, no LLM needed)
    get_embedder()
    claim_vec = embed(claim)
    page_vec = embed(page_text[:1000])
    sim = cosine_sim(claim_vec, page_vec)
    relevance = round(sim * 10, 1)

    base_result = {
        "contains_claim": sim > 0.25,
        "relevance_score": min(10, relevance),
        "version_of_claim": None,
        "source_type": "reshare" if sim > 0.4 else ("unrelated" if sim < 0.25 else "mutation"),
        "key_differences": "",
        "credibility_signals": _infer_credibility(url)
    }

    if not base_result["contains_claim"]:
        return base_result

    # If Ollama available, enrich with LLM analysis
    if ollama_available() and sim > 0.25:
        snippet = page_text[:800]
        prompt = f"""Analyze this webpage snippet for the claim below.
Claim: "{claim}"
Snippet: {snippet}
Respond ONLY with JSON:
{{"contains_claim": true/false, "relevance_score": 0-10, "version_of_claim": "how claim is stated here or null", "source_type": "original_source|reshare|mutation|debunking|unrelated", "key_differences": "what changed", "credibility_signals": "satire|fringe|mainstream|official|unknown"}}
JSON:"""
        try:
            raw = ollama_chat(prompt, max_tokens=300)
            result = parse_llm_json_object(raw)
            if result:
                result["relevance_score"] = min(10, float(result.get("relevance_score", relevance)))
                return result
        except Exception as e:
            print(f"[Ollama verify] {e}")

    return base_result

def _infer_credibility(url: str) -> str:
    url_lower = url.lower()
    if any(x in url_lower for x in [".gov", ".edu", "reuters", "bbc", "apnews", "npr"]):
        return "official"
    if any(x in url_lower for x in ["snopes", "factcheck", "politifact", "fullfact"]):
        return "debunker"
    if any(x in url_lower for x in ["nytimes", "theguardian", "wsj", "washingtonpost", "ft.com", "economist"]):
        return "mainstream"
    if any(x in url_lower for x in ["4chan", "8kun", "gab", "parler", "telegram", "infowars", "naturalnews"]):
        return "fringe"
    if any(x in url_lower for x in ["reddit", "twitter", "facebook", "youtube"]):
        return "social"
    return "unknown"

def llm_origin_summary(claim: str, hits: list) -> dict:
    if not hits:
        return rule_based_origin(claim, hits)

    hits_text = "\n".join([
        f"- {h['date']} | {h.get('analysis',{}).get('source_type','?')} | {h['url'][:80]} | {h.get('analysis',{}).get('version_of_claim','')}"
        for h in hits[:8]
    ])

    prompt = f"""You are a disinformation analyst. Given these chronologically sorted sources for a claim, determine its origin.
Claim: "{claim}"
Sources:
{hits_text}
Respond ONLY with JSON:
{{"origin_type": "satire_taken_literally|manufactured|legitimate_distorted|true_but_miscontextualized|unclear", "earliest_known_source": "url", "origin_date": "YYYY-MM-DD", "narrative": "2-3 sentence explanation", "mutation_summary": "how wording changed", "confidence": "high|medium|low"}}
JSON:"""

    if ollama_available():
        try:
            raw = ollama_chat(prompt, max_tokens=500)
            match = re.search(r'\{.*?\}', raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception as e:
            print(f"[Ollama origin] {e}")

    try:
        raw = hf_inference(prompt)
        match = re.search(r'\{.*?\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"[HF origin] {e}")

    return rule_based_origin(claim, hits)

def build_query_variants(claim: str, features: dict) -> list[str]:
    queries = llm_decompose(claim)
    fallback = rule_based_queries(claim)
    seeds = []
    seeds.extend(queries)
    seeds.extend(fallback)
    seeds.extend(features.get("noun_phrases", [])[:3])
    # include one entity anchored query for provenance
    if features.get("named_entities"):
        seeds.append(" ".join(features["named_entities"][:2]) + " first mention")

    out = []
    seen = set()
    for q in seeds:
        qn = normalize_ws(q)
        if not qn:
            continue
        key = qn.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(qn)
    return out[:5]
