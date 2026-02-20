"""Reusable Streamlit render functions for the arXiv IR UI."""

import plotly.graph_objects as go
import streamlit as st

from src.ranker import Ranker

_CHART_BG = "#141d35"
_CHART_GRID = "#1e2d4a"
_CHART_FONT = dict(color="#94a3b8", family="Space Mono", size=10)
_CHART_MARGINS = dict(l=40, r=10, t=40, b=30)

_SECTION_LABELS = {"original": "Original", "variation": "Variations", "enhanced": "Enhanced"}


def render_header(n_docs: int, ollama_ok: bool, ollama_msg: str) -> None:
    """Render the top header bar with corpus stats and Ollama status.

    Also shows a warning banner if the vector store is empty.

    Args:
        n_docs: Number of indexed documents.
        ollama_ok: Whether the Ollama server is reachable.
        ollama_msg: Human-readable Ollama status string.
    """
    dot_class = "status-online" if ollama_ok else "status-offline"
    st.markdown(
        f"""
<div class="ir-header">
  <div>
    <div class="ir-logo">arXiv <span>IR</span></div>
    <div class="ir-tagline">CS / Technology Paper Retrieval · LangChain · Ollama · ChromaDB</div>
  </div>
  <div class="ir-stats">
    <div class="ir-stat">
      <div class="ir-stat-val">{n_docs:,}</div>
      <div class="ir-stat-label">Papers Indexed</div>
    </div>
    <div class="ir-stat">
      <div class="ir-stat-val">384</div>
      <div class="ir-stat-label">Vector Dims</div>
    </div>
    <div class="ir-stat">
      <div class="ir-stat-val">MiniLM</div>
      <div class="ir-stat-label">Embed Model</div>
    </div>
    <div class="ir-ollama">
      <div class="status-dot {dot_class}"></div>
      <div class="status-text">Ollama: {ollama_msg}</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    if n_docs == 0:
        st.markdown(
            '<div class="info-banner">⚠ No documents indexed. Run <code>python src/ingest.py</code> first to populate the vector store.</div>',
            unsafe_allow_html=True,
        )


def render_suggestions_panel() -> None:
    """Render the query suggestions panel from ``st.session_state.pending_expansion``.

    Displays deduplicated suggestions grouped by type (Original, Variations,
    Enhanced), each with a "Use →" button that triggers retrieval.
    Does nothing if there is no pending expansion.
    """
    if not st.session_state.pending_expansion:
        return

    pexp = st.session_state.pending_expansion
    orig = st.session_state.pending_original_query
    model_used = "Ollama" if pexp.get("_ollama_used") else "WordNet (fallback)"

    seen: set[str] = set()
    suggestions: list[tuple[str, str, str]] = []

    def _add(kind: str, badge: str, text: str) -> None:
        t = (text or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            suggestions.append((kind, badge, t))

    _add("original", "Original", orig)
    for i, v in enumerate(pexp.get("variations", []), 1):
        _add("variation", f"Variation {i}", v)
    for i, eq in enumerate(pexp.get("enhanced_queries", []), 1):
        _add("enhanced", f"Enhanced {i}", eq)

    enhanced_count = sum(1 for k, _, _ in suggestions if k == "enhanced")
    st.markdown(
        f"<div class='suggestions-header'>Query Suggestions</div>"
        f"<div class='suggestions-subtitle'>{model_used} &nbsp;·&nbsp; "
        f"{enhanced_count} enhanced queries — pick one to search</div>",
        unsafe_allow_html=True,
    )

    current_section = None
    for kind, badge, text in suggestions:
        if kind != current_section:
            current_section = kind
            st.markdown(
                f'<div class="sug-section-label">{_SECTION_LABELS[kind]}</div>',
                unsafe_allow_html=True,
            )
        col_card, col_btn = st.columns([8, 1])
        with col_card:
            st.markdown(
                f'<div class="sug-card sug-card-{kind}">'
                f'<span class="sug-badge sug-badge-{kind}">{badge}</span>'
                f'<div class="sug-text">{text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with col_btn:
            st.markdown("<div style='padding-top:0.35rem'></div>", unsafe_allow_html=True)
            if st.button("Use →", key=f"sug_{kind}_{badge}"):
                st.session_state["_selected_query"] = text
                st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)


def render_qi_panel(ollama_model: str) -> None:
    """Render the Query Intelligence expander from ``st.session_state.expansion``.

    Shows the model used, core concepts, variations, and enhanced queries
    that were sent to the vector store. Does nothing if there is no expansion.

    Args:
        ollama_model: Display name of the currently selected Ollama model.
    """
    if not st.session_state.expansion:
        return

    exp = st.session_state.expansion
    model_used = ollama_model if exp.get("_ollama_used") else "WordNet (fallback)"
    fallback_badge = (
        "" if exp.get("_ollama_used")
        else '<span class="fallback-badge">FALLBACK</span>'
    )

    with st.expander("Query Intelligence Panel", expanded=True):
        concepts_html = "".join(f'<span class="chip">{c}</span>' for c in exp.get("core_concepts", []))
        variations_html = "".join(f'<span class="chip">{v}</span>' for v in exp.get("variations", []))
        st.markdown(
            f"""
<div class="qi-panel">
  <div class="qi-title">Query Intelligence {fallback_badge}</div>
  <div class="qi-label">Model</div>
  <div style="font-family:'Space Mono',monospace;font-size:0.75rem;color:#60a5fa">{model_used}</div>
  <div class="qi-label">Core Concepts</div>
  <div>{concepts_html}</div>
  <div class="qi-label">Query Variations</div>
  <div>{variations_html}</div>
  <div class="qi-label">Enhanced Queries → Vector Store</div>
  {"".join(f'<div class="enhanced-query" style="margin-bottom:0.4rem">{eq}</div>' for eq in exp.get("enhanced_queries", []))}
</div>
""",
            unsafe_allow_html=True,
        )


def _render_result_card(rank: int, r: dict) -> None:
    """Render a single paper result card.

    Args:
        rank: 1-based position in the result list.
        r: Ranked result dict from ``Ranker.rerank()``.
    """
    score = r["relevance_score"]
    score_color = (
        "#10b981" if score >= 80 else
        "#60a5fa" if score >= 65 else
        "#a78bfa" if score >= 50 else
        "#f59e0b" if score >= 35 else
        "#ef4444"
    )
    cat_tags = "".join(
        f'<span class="cat-tag">{c}</span>'
        for c in r.get("categories", "").split()[:4]
    )
    abstract = r.get("abstract", "")
    preview = abstract[:320] + ("…" if len(abstract) > 320 else "")

    kb, rb = r.get("keyword_boost", 0), r.get("recency_boost", 0)
    boost_parts = [f"base {r['base_score']:.1f}"]
    if kb:
        boost_parts.append(f"kw +{kb:.1f}")
    if rb:
        boost_parts.append(f"yr +{rb:.1f}")
    boost_parts.append(f"= {score:.1f}")
    boost_str = " · ".join(boost_parts)

    paper_id = r.get("id", "")
    arxiv_url = r.get("arxiv_url") or f"https://arxiv.org/abs/{paper_id.split('v')[0]}"
    pdf_url = r.get("pdf_url") or f"https://arxiv.org/pdf/{paper_id.split('v')[0]}"

    st.markdown(
        f"""
<div class="result-card">
  <div class="rank-badge">{rank}</div>
  <div class="result-title"><a href="{arxiv_url}" target="_blank" rel="noopener noreferrer">{r['title']}</a></div>
  <div class="result-meta">
    <span>👤 {r.get('authors','Unknown')[:80]}</span>
    <span>📅 {r.get('year','')}</span>
    {cat_tags}
  </div>
  <div class="relevance-row">
    <div class="bar-bg"><div class="bar-fill" style="width:{min(score,100):.1f}%"></div></div>
    <div class="relevance-score" style="color:{score_color}">{score:.1f}</div>
    <span class="score-badge {r['score_class']}">{r['score_label']}</span>
  </div>
  <div class="result-abstract">{preview}</div>
  <div class="paper-links">
    <a class="paper-link paper-link-arxiv" href="{arxiv_url}" target="_blank" rel="noopener noreferrer">↗ arXiv</a>
    <a class="paper-link paper-link-pdf" href="{pdf_url}" target="_blank" rel="noopener noreferrer">⬇ PDF</a>
  </div>
  <div class="boost-row">Score breakdown: {boost_str} &nbsp;·&nbsp; arXiv ID: {paper_id}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_analytics(results: list[dict], ranker: Ranker) -> None:
    """Render the analytics section below the result list.

    Args:
        results: Ranked result dicts.
        ranker: ``Ranker`` instance used to compute aggregations.
    """
    st.markdown('<div class="analytics-header">Analytics</div>', unsafe_allow_html=True)

    avg_s = ranker.avg_relevance(results)
    cat_dist = ranker.category_distribution(results)
    yr_dist = ranker.year_distribution(results)
    top_s = results[0]["relevance_score"]

    c1, c2, c3 = st.columns(3)
    for col, val, label in [
        (c1, len(results), "Results Returned"),
        (c2, f"{avg_s:.1f}", "Avg Relevance"),
        (c3, f"{top_s:.1f}", "Top Score"),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-box"><div class="stat-box-val">{val}</div>'
                f'<div class="stat-box-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    ch1, ch2, ch3 = st.columns(3)

    with ch1:
        fig = go.Figure(go.Histogram(
            x=[r["relevance_score"] for r in results],
            nbinsx=10,
            marker_color="#3b82f6",
            marker_line_color=_CHART_GRID,
            marker_line_width=1,
        ))
        fig.update_layout(
            title=dict(text="Relevance Distribution", font=dict(family="Syne", size=12, color="#94a3b8")),
            paper_bgcolor=_CHART_BG, plot_bgcolor=_CHART_BG, font=_CHART_FONT,
            xaxis=dict(gridcolor=_CHART_GRID, title="Score"),
            yaxis=dict(gridcolor=_CHART_GRID, title="Count"),
            margin=_CHART_MARGINS, height=230,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with ch2:
        if cat_dist:
            fig = go.Figure(go.Bar(
                x=list(cat_dist.values()), y=list(cat_dist.keys()),
                orientation="h", marker_color="#8b5cf6",
                marker_line_color=_CHART_GRID, marker_line_width=1,
            ))
            fig.update_layout(
                title=dict(text="Category Breakdown", font=dict(family="Syne", size=12, color="#94a3b8")),
                paper_bgcolor=_CHART_BG, plot_bgcolor=_CHART_BG, font=_CHART_FONT,
                xaxis=dict(gridcolor=_CHART_GRID, title="Papers"),
                yaxis=dict(gridcolor=_CHART_GRID, autorange="reversed"),
                margin=dict(l=65, r=10, t=40, b=30), height=230,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with ch3:
        if yr_dist:
            fig = go.Figure(go.Bar(
                x=list(yr_dist.keys()), y=list(yr_dist.values()),
                marker_color="#10b981",
                marker_line_color=_CHART_GRID, marker_line_width=1,
            ))
            fig.update_layout(
                title=dict(text="Year Distribution", font=dict(family="Syne", size=12, color="#94a3b8")),
                paper_bgcolor=_CHART_BG, plot_bgcolor=_CHART_BG, font=_CHART_FONT,
                xaxis=dict(gridcolor=_CHART_GRID, title="Year"),
                yaxis=dict(gridcolor=_CHART_GRID, title="Papers"),
                margin=_CHART_MARGINS, height=230,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_results(ranker: Ranker) -> None:
    """Render the full results section: result cards, analytics, or landing/empty states.

    Reads ``st.session_state.results`` and ``st.session_state.last_query``.

    Args:
        ranker: ``Ranker`` instance passed through to ``_render_analytics``.
    """
    results = st.session_state.results
    last_q = st.session_state.last_query

    if last_q and not results:
        st.markdown(
            """
<div class="empty-state">
  <div class="empty-state-icon">🔍</div>
  <div class="empty-state-title">No results found</div>
  <div>Try broadening your search, lowering the minimum relevance threshold, or removing category/year filters.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    elif results:
        st.markdown(
            f"<div style='color:#64748b;font-size:0.78rem;font-family:Space Mono,monospace;margin-bottom:0.75rem;'>"
            f"{len(results)} result{'s' if len(results) != 1 else ''} for: "
            f"<em style='color:#94a3b8'>{last_q}</em></div>",
            unsafe_allow_html=True,
        )
        for i, r in enumerate(results, 1):
            _render_result_card(i, r)
        _render_analytics(results, ranker)
    else:
        st.markdown(
            """
<div class="empty-state">
  <div class="empty-state-icon">🔬</div>
  <div class="empty-state-title">Search the arXiv CS Corpus</div>
  <div>Type a query above or click a sample in the sidebar — queries are automatically expanded by Ollama before vector search.</div>
  <div style="margin-top:0.6rem;font-size:0.72rem;color:#475569;font-family:Space Mono,monospace">
    all-MiniLM-L6-v2 · 384-dim cosine similarity · keyword + recency re-ranking
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
