# arXiv IR System

Semantic search over arXiv CS papers using vector retrieval, LLM query expansion, and re-ranking.

## Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Vector store | ChromaDB |
| Embeddings | `all-MiniLM-L6-v2` (384-dim, cosine) |
| Query expansion | Ollama (`qwen2.5:1.5b`) → NLTK WordNet fallback |
| Paper source | arXiv API (10 CS sub-categories, 20k papers) |

## Setup

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com/download)

```bash
pip install -r requirements.txt

ollama pull qwen2.5:1.5b
ollama serve                 # keep running

python src/ingest.py         # one-time: fetches & embeds 20k papers (~5 min)

streamlit run app.py         # open http://localhost:8501
```

## Project Structure

```
├── app.py                   # Streamlit entry point
├── src/
│   ├── ingest.py            # Fetch from arXiv API, embed, persist to ChromaDB
│   ├── query_engine.py      # Query expansion + vector retrieval
│   └── ranker.py            # Re-ranking + analytics
├── embeddings/
│   ├── chroma_db/           # Persisted vector store (gitignored)
│   └── meta_cache.json      # Paper metadata cache
└── prompts/                 # LLM system/human prompt templates
```

## Ranking

```
base_score  = (1 − cosine_distance / 2) × 100
keyword_boost = up to +5  (query token hits in title)
recency_boost = +2 (2022+) / +1 (2020–2021)
final_score = min(99.9, base + boosts)
```

| Label | Score |
|---|---|
| Excellent | ≥ 80 |
| High | ≥ 65 |
| Good | ≥ 50 |
| Fair | ≥ 35 |
| Low | < 35 |

## Notes

- If Ollama is offline, query expansion falls back to WordNet synonyms automatically — the UI shows a **FALLBACK** badge.
- Re-run `python src/ingest.py` to refresh the corpus (drops and rebuilds the collection).
