"""Loads and injects the application stylesheet into the Streamlit page."""

from pathlib import Path

import streamlit as st

_CSS = (Path(__file__).parent / "styles.css").read_text()


def inject_css() -> None:
    """Inject the bundled CSS into the current Streamlit page."""
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
