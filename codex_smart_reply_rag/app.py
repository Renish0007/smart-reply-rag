"""Streamlit app for the Codex Smart Reply RAG project."""

from __future__ import annotations

import streamlit as st

from smartdesk_rag.config import get_settings
from smartdesk_rag.generation import draft_reply
from smartdesk_rag.retrieval import retrieve
from smartdesk_rag.store import build_index, collection_count, configured_csv_paths


st.set_page_config(page_title="Codex Smart Reply RAG", layout="wide")


@st.cache_resource(show_spinner="Loading configuration")
def settings():
    return get_settings()


cfg = settings()

st.title("Codex Smart Reply RAG")
st.caption("Retrieve similar resolved tickets, draft a grounded support response, and show the evidence.")

with st.sidebar:
    st.header("Index")
    try:
        vector_count = collection_count(cfg)
    except Exception:
        vector_count = 0
    st.metric("Vectors", vector_count)
    top_k = st.slider("Matches", 1, 10, cfg.top_k)

    if st.button("Build / update index", use_container_width=True):
        with st.spinner("Embedding tickets and updating Chroma"):
            stats = build_index(cfg, rebuild=False)
        st.success(f"Indexed {stats['records_loaded']} records. Collection has {stats['vectors_in_collection']} vectors.")
        st.rerun()

    if st.button("Rebuild from scratch", use_container_width=True):
        with st.spinner("Clearing Chroma and rebuilding"):
            stats = build_index(cfg, rebuild=True)
        st.success(f"Rebuilt {stats['vectors_in_collection']} vectors.")
        st.rerun()

    st.divider()
    st.caption("Data files")
    for path in configured_csv_paths(cfg):
        st.code(str(path), language=None)
    st.caption(f"Generation: {'Anthropic enabled' if cfg.has_anthropic_key else 'retrieval-only mode'}")


query = st.text_area(
    "New customer message",
    height=170,
    value="My VPN keeps dropping every 10 minutes after yesterday's Windows update.",
)

col_a, col_b = st.columns([1, 1])
draft_clicked = col_a.button("Draft reply", type="primary", use_container_width=True, disabled=not query.strip())
search_clicked = col_b.button("Search only", use_container_width=True, disabled=not query.strip())

if draft_clicked:
    with st.spinner("Retrieving similar tickets and drafting"):
        result = draft_reply(cfg, query, top_k=top_k)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Draft")
        st.text_area("Agent-editable reply", value=result.draft, height=420)
        if not result.used_model:
            st.info("No Anthropic key is configured, so this is a retrieval-only support brief.")
    with right:
        st.subheader("Sources")
        for match in result.matches:
            with st.expander(f"{match.rank}. {match.ticket_id}  score {match.score:.3f}", expanded=match.rank == 1):
                st.write(match.customer_email)
                st.markdown(f"**Resolution:** {match.resolution or 'n/a'}")
                st.markdown(f"**Issue type:** {match.root_cause or 'n/a'}")
                st.markdown(f"**Product area:** {match.product_area or 'n/a'}")
                st.caption(match.source_file)

elif search_clicked:
    with st.spinner("Searching historical tickets"):
        matches = retrieve(cfg, query, top_k=top_k)

    st.subheader("Matching Tickets")
    for match in matches:
        with st.expander(f"{match.rank}. {match.ticket_id}  score {match.score:.3f}", expanded=match.rank <= 2):
            st.write(match.customer_email)
            st.markdown(f"**Resolution:** {match.resolution or 'n/a'}")
            st.markdown(f"**Issue type:** {match.root_cause or 'n/a'}")
            st.markdown(f"**Product area:** {match.product_area or 'n/a'}")
            st.caption(match.source_file)

