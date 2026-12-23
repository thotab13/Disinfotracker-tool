"""Start the DisInfoTracer server.  Usage: python run.py"""
from disinfotracer import embeddings
from disinfotracer.api import app
from disinfotracer.config import OLLAMA_MODEL
from disinfotracer.llm import ollama_available

if __name__ == "__main__":
    import uvicorn
    print("[Startup] Initializing embedder…")
    embeddings.get_embedder()
    print(f"[Startup] Embedder mode: {'TF-IDF (offline)' if embeddings._USE_TFIDF else 'sentence-transformers'}")
    print(f"[Startup] Ollama: {'✓ available (' + OLLAMA_MODEL + ')' if ollama_available() else '✗ not found — using embeddings+rules fallback'}")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
