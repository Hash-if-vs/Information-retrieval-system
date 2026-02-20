"""Streamlit entry point — wires together search logic and UI components."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)

import streamlit as st

from src.query_engine import QueryEngine
from src.ranker import Ranker
from ui.components import render_header, render_qi_panel, render_results, render_suggestions_panel
from ui.sidebar import YEAR_MAX, YEAR_MIN, render_sidebar
from ui.styles import inject_css


@st.cache_resource
def get_engine() -> QueryEngine:
    return QueryEngine()


@st.cache_resource
def get_ranker() -> Ranker:
    return Ranker()


st.set_page_config(
    page_title="arXiv IR System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

for key, default in [
    ("results", []),
    ("expansion", None),
    ("last_query", ""),
    ("pending_expansion", None),
    ("pending_original_query", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

engine = get_engine()
ranker = get_ranker()

ollama_ok, ollama_msg = engine.is_ollama_running("qwen2.5")
n_docs = engine.corpus_count()

render_header(n_docs, ollama_ok, ollama_msg)
filters = render_sidebar()

if "_pending_query" in st.session_state:
    st.session_state["search_input"] = st.session_state.pop("_pending_query")

col_input, col_btn = st.columns([5, 1])
with col_input:
    query_input = st.text_input(
        label="Search",
        label_visibility="collapsed",
        placeholder="Search CS papers — e.g. 'how computers understand images' or 'BERT NLP fine-tuning'…",
        key="search_input",
    )
with col_btn:
    search_clicked = st.button("Search", use_container_width=True)

if search_clicked and query_input.strip():
    with st.spinner("Generating query suggestions…"):
        expansion = engine.expand_query(query_input.strip(), model=filters["ollama_model"])
    st.session_state.pending_expansion = expansion
    st.session_state.pending_original_query = query_input.strip()
    st.session_state.results = []
    st.session_state.expansion = None
    st.session_state.last_query = ""

if "_selected_query" in st.session_state:
    _sq = st.session_state.pop("_selected_query")
    _pexp = st.session_state.pending_expansion or {}
    _orig = st.session_state.pending_original_query or _sq

    with st.spinner("Searching…"):
        _raw = engine.retrieve(
            _sq,
            n_results=filters["top_k"],
            category_filter=filters["category"] if filters["category"] != "All" else None,
            year_min=filters["year_min"] if filters["year_min"] > YEAR_MIN else None,
            year_max=filters["year_max"] if filters["year_max"] < YEAR_MAX else None,
        )
        _ranked = ranker.rerank(_raw, _sq)
        _ranked = [r for r in _ranked if r["relevance_score"] >= filters["min_relevance"]]
        for r in _ranked:
            print(r["year"])

    st.session_state.results = _ranked
    st.session_state.expansion = _pexp
    st.session_state.last_query = _orig
    st.session_state.pending_expansion = None
    st.session_state.pending_original_query = ""

render_suggestions_panel()
render_qi_panel(filters["ollama_model"])
render_results(ranker)
