"""Evidence scoring, clustering and the mutation chain."""
from typing import Optional

import numpy as np

from .config import RELIABILITY_PRIOR, SOURCE_BASE_PRIOR
from .embeddings import cosine_sim, embed
from .text_utils import time_prior

def score_evidence(hit: dict) -> dict:
    analysis = hit.get("analysis", {})
    rel = max(0.0, min(1.0, float(analysis.get("relevance_score", 0)) / 10.0))
    cred = RELIABILITY_PRIOR.get(analysis.get("credibility_signals", "unknown"), 0.42)
    src = SOURCE_BASE_PRIOR.get(hit.get("source", ""), 0.5)
    tprior = time_prior(hit.get("timestamp", ""))

    score = 0.55 * rel + 0.25 * cred + 0.10 * src + 0.10 * tprior
    score = round(max(0.0, min(1.0, score)), 3)

    why = (
        f"semantic={rel:.2f}, reliability={cred:.2f}, source_prior={src:.2f}, "
        f"time_prior={tprior:.2f}"
    )
    return {
        "evidence_score": score,
        "semantic_score": round(rel, 3),
        "reliability_prior": round(cred, 3),
        "source_prior": round(src, 3),
        "time_prior": round(tprior, 3),
        "why_this_source": why,
    }

def pick_earliest_high_confidence(hits: list) -> Optional[dict]:
    if not hits:
        return None
    filtered = [h for h in hits if h.get("evidence", {}).get("evidence_score", 0) >= 0.58]
    if not filtered:
        return None
    filtered.sort(key=lambda x: (x.get("timestamp", "99999999999999"), -x.get("evidence", {}).get("evidence_score", 0)))
    return filtered[0]

def assign_mutation_clusters(hits: list, sim_threshold: float = 0.84) -> list[dict]:
    ordered = sorted(hits, key=lambda x: x.get("timestamp", "99999999999999"))
    centroids = []
    clustered = []

    for hit in ordered:
        snippet = (hit.get("analysis", {}).get("version_of_claim") or hit.get("text_snippet") or "")[:500]
        if not snippet.strip():
            hit["cluster_id"] = len(centroids) + 1
            v = embed(hit.get("claim", "") + " " + hit.get("url", ""))
            centroids.append(v)
            clustered.append(hit)
            continue

        vec = embed(snippet)
        best_idx = -1
        best_sim = -1.0
        for i, c in enumerate(centroids):
            s = cosine_sim(vec, c)
            if s > best_sim:
                best_sim = s
                best_idx = i

        if best_idx >= 0 and best_sim >= sim_threshold:
            hit["cluster_id"] = best_idx + 1
            centroids[best_idx] = (np.array(centroids[best_idx]) + np.array(vec)) / 2.0
        else:
            centroids.append(vec)
            hit["cluster_id"] = len(centroids)
        clustered.append(hit)

    return clustered

def build_mutation_chain(hits: list) -> list:
    verified = [h for h in hits if h.get("analysis", {}).get("contains_claim")]
    verified = assign_mutation_clusters(verified)
    verified.sort(key=lambda x: x.get("timestamp", "99999999999999"))
    chain = []
    prev_version = None
    prev_cluster = None
    for i, hit in enumerate(verified[:10]):
        version = hit.get("analysis", {}).get("version_of_claim")
        cluster_id = hit.get("cluster_id")
        chain.append({
            "step": i + 1,
            "url": hit["url"],
            "date": hit["date"],
            "source_type": hit.get("analysis", {}).get("source_type", "unknown"),
            "version": version,
            "cluster_id": cluster_id,
            "changed_from_prev": bool((version and prev_version and version != prev_version) or (prev_cluster and cluster_id != prev_cluster)),
            "credibility": hit.get("analysis", {}).get("credibility_signals", "unknown"),
            "relevance": hit.get("analysis", {}).get("relevance_score", 0),
            "evidence_score": hit.get("evidence", {}).get("evidence_score", 0),
            "why_this_source": hit.get("evidence", {}).get("why_this_source", ""),
        })
        if version:
            prev_version = version
        prev_cluster = cluster_id
    return chain
