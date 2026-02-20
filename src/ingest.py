"""Fetches arXiv CS papers, embeds them with all-MiniLM-L6-v2, and persists to ChromaDB."""

import json
from pathlib import Path

import arxiv
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

_ROOT = Path(__file__).parent.parent


class Ingester:
    """Fetches papers from the arXiv API and indexes them into a ChromaDB vector store.

    Class constants control the target corpus size, embedding model, and which
    arXiv CS sub-categories to include. Re-running ``run()`` drops the existing
    collection and re-indexes from scratch.
    """

    DOCS_PER_CATEGORY = 2000  # arXiv API hard-limits pagination to 10k results per query
    EMBED_MODEL = "all-MiniLM-L6-v2"
    COLLECTION_NAME = "arxiv_cs_papers"
    CATEGORIES = [
        "cs.AI",
        "cs.LG",
        "cs.CV",
        "cs.CL",
        "cs.IR",
        "cs.SE",
        "cs.DB",
        "cs.NI",
        "cs.CR",
        "cs.RO",
    ]

    def __init__(self):
        self.chroma_path = _ROOT / "embeddings" / "chroma_db"
        self.meta_cache = _ROOT / "embeddings" / "meta_cache.json"

    def _result_to_document(self, result: arxiv.Result) -> Document:
        """Convert a single arXiv API result into a LangChain Document.

        The page content is ``"{title}. {abstract}"`` — the string the embedding
        model sees. Metadata fields are stored separately for filtering and display.

        Args:
            result: A result object returned by the arXiv API client.

        Returns:
            A LangChain Document with page content and structured metadata.
        """
        paper_id = result.get_short_id()
        title = result.title.strip().replace("\n", " ")
        abstract = result.summary.strip().replace("\n", " ")
        arxiv_id = paper_id.split("v")[0]
        print(title)
        return Document(
            page_content=f"{title}. {abstract}",
            metadata={
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract[:1000],
                "categories": " ".join(result.categories),
                "authors": ", ".join(a.name for a in result.authors[:5])[:200],
                "year": str(result.published.year),
                "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            },
        )

    def run(self) -> None:
        """Execute the full ingestion pipeline.

        Steps:
            1. Fetch up to ``DOCS_PER_CATEGORY`` papers per category (one query
               each) to stay within the arXiv API's 10k pagination limit.
            2. Deduplicate across categories by paper ID.
            3. Load the ``EMBED_MODEL`` sentence-transformer.
            4. Drop any existing ChromaDB collection with the same name.
            5. Embed all documents in batches and persist to ChromaDB.
            6. Write a flat JSON metadata cache alongside the vector store.
        """
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        target = self.DOCS_PER_CATEGORY * len(self.CATEGORIES)
        print(f"Querying arXiv API — {self.DOCS_PER_CATEGORY} papers × {len(self.CATEGORIES)} categories (target: ~{target})…\n")

        client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)

        docs, meta = [], {}
        for cat in self.CATEGORIES:
            print(f"  Fetching {cat}…")
            search = arxiv.Search(
                query=f"cat:{cat}",
                max_results=self.DOCS_PER_CATEGORY,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )
            cat_count = 0
            for result in client.results(search):
                paper_id = result.get_short_id()
                if paper_id in meta:
                    continue  # skip duplicates across categories
                doc = self._result_to_document(result)
                docs.append(doc)
                meta[paper_id] = doc.metadata
                cat_count += 1
            print(f"    → {cat_count} new papers")

        print(f"\nFetched {len(docs)} unique papers.")
        print(f"Loading embedding model: {self.EMBED_MODEL}…")

        embeddings = HuggingFaceEmbeddings(
            model_name=self.EMBED_MODEL,
            encode_kwargs={"batch_size": 64},
        )

        try:
            chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))
            chroma_client.delete_collection(self.COLLECTION_NAME)
            print("Dropped existing collection.")
        except Exception:
            pass

        print("Embedding & persisting…")
        vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            collection_name=self.COLLECTION_NAME,
            persist_directory=str(self.chroma_path),
            collection_metadata={"hnsw:space": "cosine"},
        )

        with open(self.meta_cache, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        total = vectorstore._collection.count()
        print(f"\n✓ {total} documents indexed.")
        print(f"  Collection : {self.COLLECTION_NAME}")
        print(f"  Store path : {self.chroma_path}")
        print(f"  Meta cache : {self.meta_cache}")


if __name__ == "__main__":
    Ingester().run()
