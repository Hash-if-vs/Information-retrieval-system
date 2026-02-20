"""Renders the sidebar filters and sample query buttons."""

import streamlit as st

YEAR_MIN = 2010
YEAR_MAX = 2026

_CS_CATS = [
    "All", "cs.AI", "cs.LG", "cs.CV", "cs.CL", "cs.IR",
    "cs.SE", "cs.DB", "cs.NI", "cs.CR", "cs.RO",
]

_OLLAMA_MODELS = ["qwen2.5:1.5b", "llama3.2:3b", "llama3.2", "mistral", "gemma2"]

_SAMPLE_QUERIES = [
    "transformer attention mechanism",
    "graph neural networks node classification",
    "federated learning privacy preservation",
    "object detection real-time video",
    "large language models fine-tuning",
    "reinforcement learning reward shaping",
    "anomaly detection time series",
    "knowledge graph embedding",
    "convolutional neural network image classification",
    "natural language processing named entity recognition",
]


def render_sidebar() -> dict:
    """Render the sidebar and return the selected filter values.

    Returns:
        Dict with keys ``category``, ``year_min``, ``year_max``,
        ``min_relevance``, ``top_k``, and ``ollama_model``.
    """
    with st.sidebar:
        st.markdown("### Filters")
        category = st.selectbox("CS Category", _CS_CATS, index=0)
        year_min, year_max = st.slider("Publication Year", YEAR_MIN, YEAR_MAX, (YEAR_MIN, YEAR_MAX))
        min_relevance = st.slider("Min Relevance Score", 0, 90, 0, step=5)
        top_k = st.slider("Top-K Results", 5, 30, 10, step=5)

        st.markdown("---")
        st.markdown("### LLM Model")
        ollama_model = st.selectbox("Ollama Model", _OLLAMA_MODELS, index=0)

        st.markdown("---")
        st.markdown("### Sample Queries")
        for sq in _SAMPLE_QUERIES:
            if st.button(sq, key=f"sq_{sq}", use_container_width=True):
                st.session_state["_pending_query"] = sq
                st.rerun()

    return {
        "category": category,
        "year_min": year_min,
        "year_max": year_max,
        "min_relevance": min_relevance,
        "top_k": top_k,
        "ollama_model": ollama_model,
    }
