"""FastAPI app: the trace pipeline, status and web page."""
import hashlib, json, time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import INDEX_HTML, OLLAMA_MODEL
from .evidence import build_mutation_chain, pick_earliest_high_confidence, score_evidence
from .llm import build_query_variants, llm_origin_summary, llm_verify, ollama_available
from .search import (
    archive_is_search, bing_news_free, commoncrawl_search, ddg_search, ddg_web_search,
    google_scholar_search, reddit_search, scrape_url, twitter_search, wayback_search,
)
from .storage import get_db
from .text_utils import canonicalize_url, claim_features, domain_of, timestamp_to_date

app = FastAPI(title="DisInfoTracer OSS")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class TraceRequest(BaseModel):
    claim: str

@app.get("/status")
async def status():
    ollama_ok = ollama_available()
    return {
        "ollama": ollama_ok,
        "ollama_model": OLLAMA_MODEL if ollama_ok else None,
        "embedder": "all-MiniLM-L6-v2",
        "mode": "ollama+embeddings" if ollama_ok else "embeddings+rules",
        "free_apis": ["wayback_cdx", "duckduckgo", "commoncrawl", "bing_news_rss", 
                      "reddit", "twitter", "archive_is", "google_scholar"]
    }

@app.post("/trace")
async def trace_claim(req: TraceRequest):
    if not req.claim.strip():
        raise HTTPException(400, "Claim cannot be empty")

    claim = req.claim.strip()
    features = claim_features(claim)
    cleaned_claim = features["cleaned_claim"]
    trace_id = hashlib.md5(f"{claim}{time.time()}".encode()).hexdigest()[:12]

    # Step 1: Decompose
    queries = build_query_variants(cleaned_claim, features)
    print(f"[Trace] Queries: {queries}")

    # Step 2: Search all sources (with fallback chain)
    all_hits, seen_urls, seen_domains = [], set(), set()
    source_counter = {}

    def add_hit(hit: dict):
        url = hit.get("original_url") or hit.get("url") or ""
        canon = canonicalize_url(url)
        dom = domain_of(canon)
        if not canon:
            return
        # Deduplicate by canonical URL and soft-dedupe by domain density.
        if canon in seen_urls:
            return
        if dom in seen_domains and len([h for h in all_hits if h.get("domain") == dom]) >= 3:
            return
        seen_urls.add(canon)
        if dom:
            seen_domains.add(dom)
        hit["url"] = canon
        hit["original_url"] = canon
        hit["domain"] = dom
        if hit.get("date") == "unknown":
            hit["timestamp"] = hit.get("timestamp") or "99999999999999"
        hit["date"] = hit.get("date") or timestamp_to_date(hit.get("timestamp", ""))
        source = hit.get("source", "unknown")
        source_counter[source] = source_counter.get(source, 0) + 1
        all_hits.append(hit)

    for query in queries[:4]:
        # Primary searches (fast, reliable)
        for hit in ddg_search(query):
            add_hit(hit)
        for hit in ddg_web_search(query, max_results=8):
            add_hit(hit)
        
        # Archive searches (with short timeout tolerance)
        for hit in wayback_search(query, max_results=6):
            add_hit(hit)
        
        # Fallback searches (when primary sources timeout)
        for hit in reddit_search(query):
            add_hit(hit)
        
        for hit in twitter_search(query):
            add_hit(hit)
        
        # Try academic sources
        for hit in google_scholar_search(query):
            add_hit(hit)
        
        # Alternative archives
        for hit in archive_is_search(query):
            add_hit(hit)
        
        # Try Common Crawl with timeout protection
        try:
            for hit in commoncrawl_search(query):
                add_hit(hit)
        except Exception as e:
            print(f"[Trace] Common Crawl timeout, continuing with other sources: {e}")
        
        for hit in bing_news_free(query):
            add_hit(hit)
        
        time.sleep(0.1)  # Reduce sleep time since we have fallbacks

    all_hits.sort(key=lambda x: x.get("timestamp", "99999999999999"))
    candidates = all_hits[:24]
    print(f"[Trace] {len(candidates)} candidates to verify")

    # Step 3: Scrape + verify with embeddings
    verified_hits = []
    for hit in candidates:
        text = scrape_url(hit["url"])
        analysis = llm_verify(cleaned_claim, text, hit["url"], hit["date"])
        hit["text_snippet"] = text[:300] if text else ""
        hit["analysis"] = analysis
        hit["claim"] = cleaned_claim
        hit["evidence"] = score_evidence(hit)
        if analysis.get("relevance_score", 0) >= 2.5:
            verified_hits.append(hit)
        time.sleep(0.15)

    verified_hits.sort(key=lambda x: (x.get("timestamp", "99999999999999"), -x.get("evidence", {}).get("evidence_score", 0)))
    print(f"[Trace] {len(verified_hits)} verified hits")

    # Step 4: Origin analysis
    origin = llm_origin_summary(cleaned_claim, verified_hits)
    mutation_chain = build_mutation_chain(verified_hits)
    earliest_best = pick_earliest_high_confidence(verified_hits)

    timeline = [{
        "date": h["date"], "url": h["url"], "source": h["source"],
        "domain": h.get("domain", ""),
        "source_type": h.get("analysis", {}).get("source_type", "unknown"),
        "relevance": h.get("analysis", {}).get("relevance_score", 0),
        "credibility": h.get("analysis", {}).get("credibility_signals", "unknown"),
        "snippet": h.get("text_snippet", "")[:200],
        "evidence_score": h.get("evidence", {}).get("evidence_score", 0),
        "why_this_source": h.get("evidence", {}).get("why_this_source", ""),
        "cluster_id": h.get("cluster_id"),
    } for h in verified_hits[:15]]

    earliest = earliest_best
    if not earliest and origin.get("confidence") != "high":
        origin["origin_type"] = "unclear"
        origin["confidence"] = "low"
        origin["narrative"] = "No high-confidence evidence node was found. The claim remains unresolved with available open-web sources."

    result = {
        "trace_id": trace_id,
        "claim": claim,
        "cleaned_claim": cleaned_claim,
        "claim_features": features,
        "queries": queries,
        "retrieval_stats": {
            "sources_scanned": source_counter,
            "candidate_count": len(candidates),
            "verified_count": len(verified_hits),
            "unique_domains": len({h.get("domain", "") for h in all_hits if h.get("domain")}),
        },
        "hits": timeline,
        "earliest": {
            "url": earliest["url"], "date": earliest["date"],
            "source": earliest["source"],
            "snippet": earliest.get("text_snippet", "")[:400],
            "analysis": earliest.get("analysis", {}),
            "evidence": earliest.get("evidence", {}),
            "why_this_source": earliest.get("evidence", {}).get("why_this_source", ""),
        } if earliest else None,
        "origin_analysis": origin,
        "mutation_chain": mutation_chain,
        "timeline": timeline,
        "llm_mode": "ollama" if ollama_available() else "embeddings+rules",
        "hackathon_plan": {
            "day1": [
                "Implement retrieval adapters across search, archives, social, and news",
                "Canonical URL/domain deduplication",
                "Evidence scoring (semantic + reliability + source prior + time prior)",
                "Timeline API with earliest high-confidence node selection"
            ]
        }
    }

    db = get_db()
    db.execute("INSERT OR REPLACE INTO traces VALUES (?,?,?,?)",
               (trace_id, claim, json.dumps(result), time.time()))
    db.commit()
    return result

@app.get("/trace/{trace_id}")
async def get_trace(trace_id: str):
    db = get_db()
    row = db.execute("SELECT result FROM traces WHERE id=?", (trace_id,)).fetchone()
    if not row: raise HTTPException(404, "Trace not found")
    return json.loads(row[0])

@app.get("/")
async def root():
    return FileResponse(INDEX_HTML)
