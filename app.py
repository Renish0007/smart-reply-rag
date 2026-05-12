"""Streamlit UI for the Smart Reply RAG prototype.

Run with:  streamlit run app.py
"""
import streamlit as st
from src.config import CSV_PATH, TOP_K
from src.index_builder import build_index
from src.smart_reply import draft_reply

st.set_page_config(page_title="Smart Reply — eTask Prototype", layout="wide")
st.title("📧 Smart Reply — eTask RAG Prototype")
st.caption("Retrieves the most similar closed tickets and drafts a fresh reply with Claude. Agent reviews, edits, sends.")


@st.cache_resource(show_spinner="Loading / building the vector index... (first run takes a few minutes)")
def get_index():
    return build_index(CSV_PATH, force_rebuild=False)


with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K similar tickets", 1, 10, TOP_K)
    if st.button("🔄 Rebuild index from CSV"):
        st.cache_resource.clear()
        build_index(CSV_PATH, force_rebuild=True)
        st.success("Index rebuilt. Reload the page.")
    st.markdown("---")
    st.markdown("**CSV:** `" + CSV_PATH + "`")

index = get_index()

query = st.text_area(
    "New customer email",
    height=180,
    placeholder="Paste the incoming customer email here...",
    value="Hi team, I can't log in to my laptop this morning. It says my password is incorrect but I haven't changed it. Please help.",
)

if st.button("✨ Draft reply", type="primary", disabled=not query.strip()):
    with st.spinner("Retrieving similar tickets and drafting with Claude..."):
        result = draft_reply(index, query, top_k=top_k)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("📝 Draft reply")
        edited = st.text_area("Edit before sending:", value=result.draft, height=420)
        st.download_button("Copy / download draft", edited, file_name="draft_reply.txt")

    with col2:
        st.subheader(f"🔎 Top {len(result.sources)} similar past tickets")
        for i, s in enumerate(result.sources, 1):
            with st.expander(f"#{i}  ·  ticket {s.ticket_id}  ·  similarity {s.score:.3f}"):
                st.markdown(f"**Root cause:** {s.root_cause or '_n/a_'}")
                st.markdown(f"**Resolution:** {s.resolution or '_n/a_'}")
                st.markdown("**Original customer email:**")
                st.write(s.customer_email)
