# DisInfoTracer OSS

Give it a claim, and it searches free web sources for earlier mentions, scores
them, and shows a timeline of how the claim spread and changed. Prototype; no
paid APIs or keys needed.

![Pipeline: preprocessing, query generation, retrieval, verification, scoring, origin analysis, output](docs/pipeline.png)

> Results are leads to investigate, not proof of where a claim started.

## How it works

1. **Clean the claim** and pull out names, phrases and years.
2. **Generate search queries** with an LLM, or with rules if none is available.
3. **Search** Wayback Machine, DuckDuckGo, Common Crawl and Bing News. Reddit,
   X/Twitter, Google Scholar and Archive.today are searched through DuckDuckGo.
4. **Scrape and compare** up to 24 pages with the claim by text similarity.
5. **Score the evidence**: 55% relevance, 25% source reliability, 10% search
   source, 10% age.
6. **Show the results**: earliest likely source, origin type, timeline, and how
   the wording changed.

## Quick start

```bash
git clone https://github.com/thotab13/Disinfotracker-tool.git
cd Disinfotracker-tool
pip install -r requirements.txt
python run.py
```

Open http://localhost:8000. The first start can take a few minutes while the
similarity model (`all-MiniLM-L6-v2`) downloads. If it can't be loaded, the app
uses simpler word matching.

### Optional: better analysis with a local LLM

Install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3      # or mistral, or phi3 (smaller and faster)
```

The app finds Ollama automatically. To change the settings, set these
environment variables before starting:

| Variable | Default |
|---|---|
| `OLLAMA_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `llama3` |

### Privacy

Search queries based on your claim go to the search services above. Without
Ollama, the claim is also sent to HuggingFace's public API before the app falls
back to rules. The server accepts connections from your whole network and has no
login, so don't expose it to the internet.

## API

| Request | Returns |
|---|---|
| `GET /status` | which LLM mode is active |
| `POST /trace` with `{"claim": "..."}` | full trace result |
| `GET /trace/{trace_id}` | a saved trace |

## Folder structure

```
├── run.py                 start the server
├── requirements.txt
├── disinfotracer/
│   ├── api.py             web endpoints and the trace pipeline
│   ├── text_utils.py      claim cleaning, URL and date helpers
│   ├── llm.py             queries, verification, origin analysis
│   ├── search.py          search sources and page scraper
│   ├── embeddings.py      text similarity
│   ├── evidence.py        scoring, clustering, mutation chain
│   ├── storage.py         SQLite cache and saved traces
│   ├── config.py          settings and scoring weights
│   └── static/index.html  web page
├── docs/
│   ├── pipeline.png
│   └── Digital_Plugin_Liability.pptx
└── data/                  created on first run, not in Git
```

**To add a search source**, write a function in `search.py` like
`wayback_search()` and call it in `trace_claim()` in `api.py`.

## Known limitations

- Pages from DuckDuckGo's instant results have no date, but are sorted as the
  oldest. One of them can wrongly be shown as the earliest source.
- Bing News dates are not read, so those results show as "unknown".
- Wayback Machine results are read from the live page, not the archived copy,
  so the text may differ from what was there on the listed date.
- Wayback Machine and Common Crawl are searched by web address, not page text.
- For some topics (such as 5G, elections or climate) the rules assign an origin
  type from keywords alone, not from evidence.
- Accuracy has not been formally evaluated.
