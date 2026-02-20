"""Query expansion and vector retrieval against the arXiv ChromaDB collection."""

import json
import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

import requests
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

_ROOT = Path(__file__).parent.parent
_PROMPTS_DIR = _ROOT / "prompts"

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", (_PROMPTS_DIR / "system.txt").read_text()),
        ("human", (_PROMPTS_DIR / "human.txt").read_text()),
    ]
)


class QueryEngine:
    """Handles query expansion and semantic retrieval for the arXiv IR system.

    Expansion uses an Ollama-hosted LLM (via a LangChain LCEL chain) to produce
    structured query variants. If Ollama is unavailable, it falls back to NLTK
    WordNet synonym expansion. Retrieval is backed by ChromaDB with cosine
    similarity using ``all-MiniLM-L6-v2`` embeddings.

    The embedding model and vector store are loaded lazily on first use and
    retained for the lifetime of the instance.
    """

    OLLAMA_BASE = "http://localhost:11434"
    EMBED_MODEL = "all-MiniLM-L6-v2"
    COLLECTION_NAME = "arxiv_cs_papers"
    DEFAULT_MODEL = "qwen2.5:1.5b"

    def __init__(self):
        self._chroma_path = _ROOT / "embeddings" / "chroma_db"
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._vectorstore: Optional[Chroma] = None

    def _get_embeddings(self) -> HuggingFaceEmbeddings:
        """Return the shared embedding model, loading it on first call."""
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.EMBED_MODEL,
                encode_kwargs={"batch_size": 64},
            )
        return self._embeddings

    def _get_vectorstore(self) -> Chroma:
        """Return the shared ChromaDB vector store, connecting on first call."""
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name=self.COLLECTION_NAME,
                embedding_function=self._get_embeddings(),
                persist_directory=str(self._chroma_path),
            )
        return self._vectorstore

    def is_ollama_running(self, model: str = DEFAULT_MODEL) -> tuple[bool, str]:
        """Check whether the Ollama server is reachable and has the given model pulled.

        Args:
            model: The model name to look for in the server's pulled-model list.

        Returns:
            A ``(ok, message)`` tuple where ``ok`` is True if the server is up.
        """
        try:
            resp = requests.get(f"{self.OLLAMA_BASE}/api/tags", timeout=3)
            if resp.status_code == 200:
                pulled = [m["name"] for m in resp.json().get("models", [])]
                if any(model in m for m in pulled):
                    return True, f"Connected · {model}"
                return True, f"Running (pull {model} to enable)"
            return False, "Ollama returned non-200"
        except Exception:
            return False, "Offline"

    def _parse_json(self, text: str) -> dict:
        """Extract the first JSON object from a raw LLM response string.

        Args:
            text: Raw string output from the LLM.

        Returns:
            Parsed dict of the extracted JSON object.

        Raises:
            ValueError: If no JSON object is found in ``text``.
        """
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError(f"No JSON found: {text[:300]}")
        return json.loads(match.group())

    def _build_chain(self, model: str):
        """Construct the LCEL expansion chain for a given Ollama model.

        The chain is: ``ChatPromptTemplate | ChatOllama | StrOutputParser | _parse_json``.

        Args:
            model: Ollama model identifier (e.g. ``"qwen2.5:1.5b"``).

        Returns:
            A runnable LangChain chain that accepts ``{"query": str}`` and returns a dict.
        """
        llm = ChatOllama(
            model=model,
            temperature=0,
            base_url=self.OLLAMA_BASE,
            format="json",
        )
        return _PROMPT | llm | StrOutputParser() | RunnableLambda(self._parse_json)

    def _ollama_expand(self, query: str, model: str) -> dict:
        """Invoke the LCEL chain to expand a query using the Ollama LLM.

        Args:
            query: The raw user search query.
            model: Ollama model identifier to use for expansion.

        Returns:
            Structured expansion dict with ``core_concepts``, ``variations``,
            and ``enhanced_queries`` keys.
        """
        return self._build_chain(model).invoke({"query": query})

    def _wordnet_expand(self, query: str) -> dict:
        """Expand a query using NLTK WordNet synonym lookup.

        Downloads the WordNet and OMW corpora on first use if not already present.
        Used as a fallback when Ollama is unavailable.

        Args:
            query: The raw user search query.

        Returns:
            Expansion dict in the same shape as ``_ollama_expand``, plus
            ``_fallback: True``.
        """
        import nltk

        for corpus in ("wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{corpus}")
            except LookupError:
                nltk.download(corpus, quiet=True)
        from nltk.corpus import wordnet

        tokens = [t for t in query.lower().split() if len(t) > 2]
        synonyms: set[str] = set()
        for token in tokens:
            for syn in wordnet.synsets(token):
                for lemma in syn.lemmas():
                    name = lemma.name().replace("_", " ")
                    if name.lower() != token:
                        synonyms.add(name)

        syn_list = list(synonyms)[:12]
        extra = " ".join(syn_list[:5]) if syn_list else ""
        return {
            "core_concepts": tokens[:5],
            "variations": [
                query,
                query + (" " + " ".join(syn_list[:3]) if syn_list else ""),
                " ".join(syn_list[:6]) if syn_list else query,
            ],
            "enhanced_queries": [
                (query + " " + extra).strip(),
                (
                    (query + " " + " ".join(syn_list[3:8])).strip()
                    if len(syn_list) > 3
                    else query
                ),
                (" ".join(syn_list[:8]) + " " + query).strip() if syn_list else query,
            ],
            "_fallback": True,
        }

    def expand_query(self, query: str, model: str = DEFAULT_MODEL) -> dict:
        """Expand a search query, falling back to WordNet if Ollama fails.

        Always returns a dict with at minimum the keys ``core_concepts``,
        ``variations``, ``enhanced_queries``, ``_ollama_used``, and ``_fallback``.

        Args:
            query: The raw user search query.
            model: Ollama model to attempt first.

        Returns:
            Expansion dict annotated with ``_ollama_used`` (bool).
        """
        try:
            result = self._ollama_expand(query, model)
            result.setdefault("_fallback", False)
            result["_ollama_used"] = True
            return result
        except Exception:
            result = self._wordnet_expand(query)
            result["_ollama_used"] = False
            return result

    def retrieve(
        self,
        query: str,
        n_results: int = 10,
        category_filter: Optional[str] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
    ) -> list[dict]:
        """Embed a query and retrieve the top matching papers from ChromaDB.

        When filters are applied, fetches up to ``n_results * 5`` candidates
        from the vector store before filtering, then trims to ``n_results``.
        The returned dicts include the raw cosine ``distance`` field needed
        by the ``Ranker``.

        Args:
            query: The search string to embed and retrieve against.
            n_results: Maximum number of results to return after filtering.
            category_filter: If set, only include papers whose ``categories``
                field contains this arXiv sub-category (e.g. ``"cs.LG"``).
            year_min: Exclude papers published before this year.
            year_max: Exclude papers published after this year.

        Returns:
            List of paper dicts, each containing ``id``, ``title``, ``abstract``,
            ``categories``, ``authors``, ``year``, ``arxiv_url``, ``pdf_url``,
            and ``distance``.
        """
        vs = self._get_vectorstore()
        total = vs._collection.count()
        if total == 0:
            return []

        needs_filter = bool(category_filter or year_min or year_max)
        fetch_n = min(total, n_results * 5 if needs_filter else n_results)
        docs_and_scores = vs.similarity_search_with_score(query, k=fetch_n)

        results = []
        for doc, distance in docs_and_scores:
            meta = doc.metadata
            logger.debug("year: %s", meta.get("year"))
            if category_filter and category_filter not in meta.get("categories", ""):
                continue
            if year_min or year_max:
                try:
                    year_int = int(meta.get("year", "0"))
                except (ValueError, TypeError):
                    year_int = 0
                if year_min and year_int < year_min:
                    continue
                if year_max and year_int > year_max:
                    continue

            results.append(
                {
                    "id": meta.get("paper_id", ""),
                    "title": meta.get("title", ""),
                    "abstract": meta.get("abstract", ""),
                    "categories": meta.get("categories", ""),
                    "authors": meta.get("authors", ""),
                    "year": meta.get("year", ""),
                    "arxiv_url": meta.get("arxiv_url", ""),
                    "pdf_url": meta.get("pdf_url", ""),
                    "distance": distance,
                }
            )

            if len(results) >= n_results:
                break
        return results

    def corpus_count(self) -> int:
        """Return the total number of documents in the vector store, or 0 on error."""
        try:
            return self._get_vectorstore()._collection.count()
        except Exception:
            return 0
