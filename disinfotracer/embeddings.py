"""Semantic similarity: sentence-transformers, falling back to TF-IDF."""
import numpy as np

_embedder = None
_USE_TFIDF = False

def get_embedder():
    global _embedder, _USE_TFIDF
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        print("[INFO] Loading sentence-transformer (all-MiniLM-L6-v2)…")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("[INFO] Sentence-transformer ready.")
        _USE_TFIDF = False
    except Exception as e:
        print(f"[INFO] sentence-transformers unavailable ({e}). Using TF-IDF fallback.")
        _embedder = "tfidf"
        _USE_TFIDF = True
    return _embedder

def _tfidf_vec(text: str) -> np.ndarray:
    """Lightweight bag-of-words vector for offline similarity."""
    import re, hashlib
    from collections import Counter
    tokens = re.findall(r'\b[a-z]{3,}\b', text.lower())
    stops = {'the','and','for','that','with','this','are','was','were','have','has',
             'from','they','their','been','will','its','not','but','can','all','more'}
    tokens = [t for t in tokens if t not in stops]
    counts = Counter(tokens)
    vec = np.zeros(512)
    for word, cnt in counts.items():
        idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % 512
        vec[idx] += cnt
    norm = np.linalg.norm(vec)
    return vec / (norm + 1e-9)

def embed(text: str) -> np.ndarray:
    emb = get_embedder()
    if _USE_TFIDF:
        return _tfidf_vec(text)
    return emb.encode(text)

def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
