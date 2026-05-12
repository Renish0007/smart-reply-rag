"""Streamlit multi-turn CHAT UI for the eTask Smart Reply RAG prototype.

Run with:  streamlit run chat_app.py

Differences vs. app.py:
- Conversation stays alive across turns (session_state).
- Each user turn fires a fresh RAG retrieval, so follow-ups stay grounded.
- Retrieved past tickets are shown per-turn in a collapsible panel so the
  audience can see the RAG evidence every time.
"""
from __future__ import annotations
import streamlit as st

from src.config import CSV_PATH, TOP_K
from src.index_builder import build_index
from src.smart_reply import ChatMessage, chat_reply


st.set_page_config(
    page_title="Smart Reply Chatbot — eTask Prototype",
    page_icon="💬",
    layout="wide",
)

st.title("💬 Smart Reply Chatbot")
st.caption(
    "Ask anything. Each turn retrieves the top-K most similar past tickets from "
    "our archive and Claude drafts a grounded reply. Full conversation memory."
)


# --- one-time index load (cached across reruns) ------------------------------
@st.cache_resource(show_spinner="Loading vector index (first run warms up the embedding model)...")
def get_index():
    return build_index(CSV_PATH, force_rebuild=False)


index = get_index()


# --- session state -----------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list[ChatMessage]
if "turn_sources" not in st.session_state:
    st.session_state.turn_sources = []  # list[list[SimilarTicket]] — aligned 1:1 with assistant turns


# --- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K similar tickets per turn", 1, 10, TOP_K)

    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.session_state.turn_sources = []
        st.rerun()

    st.markdown("---")
    st.markdown("### Try these (click to send)")
    suggestions = [
        "My VPN keeps dropping every 10 minutes. Started after the Windows update.",
        "I lost my phone and my MFA is tied to it. I can't get into my email.",
        "Outlook is stuck on 'Connecting...' for over an hour. Restart didn't help.",
        "Someone tried to brute-force my account — 40 failed logins overnight.",
        "I got a phishing-looking email from 'the CEO' asking for gift cards.",
        "Our Salesforce SSO broke this morning — everyone lands on the login page.",
        "I was double-charged for the annual plan. Can I get a refund?",
        "How do I set up a recurring weekly CSV export to our SFTP?",
    ]
    for i, s in enumerate(suggestions):
        if st.button(s, key=f"suggest_{i}", use_container_width=True):
            # queue the suggestion as the next user turn
            st.session_state._pending_input = s
            st.rerun()


# --- replay the conversation so far ------------------------------------------
def _render_source_card(idx: int, sources):
    if not sources:
        return
    with st.expander(f"🔎 Retrieval — top {len(sources)} past tickets used for this reply"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**#{i} · ticket {s.ticket_id} · similarity {s.score:.3f}**")
            if s.root_cause:
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;**Root cause:** {s.root_cause}")
            if s.resolution:
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;**Resolution:** {s.resolution}")
            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;**Original ticket text:**")
            st.code(s.customer_email, language=None)


assistant_turn_idx = 0
for msg in st.session_state.history:
    with st.chat_message(msg.role):
        st.markdown(msg.content)
        if msg.role == "assistant":
            # show the retrieval cards that went into THIS turn
            if assistant_turn_idx < len(st.session_state.turn_sources):
                _render_source_card(assistant_turn_idx, st.session_state.turn_sources[assistant_turn_idx])
            assistant_turn_idx += 1


# --- accept new input (either typed OR queued from sidebar) ------------------
user_input = st.chat_input("Ask a support question...")
if not user_input and "_pending_input" in st.session_state:
    user_input = st.session_state.pop("_pending_input")

if user_input:
    # 1. Echo the user turn immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Call the RAG + Claude chat path
    with st.chat_message("assistant"):
        with st.spinner("Retrieving similar past tickets and drafting reply..."):
            turn = chat_reply(
                index=index,
                history=st.session_state.history,
                user_message=user_input,
                top_k=top_k,
            )
        st.markdown(turn.reply)
        _render_source_card(len(st.session_state.turn_sources), turn.sources)

    # 3. Persist both turns into session history
    st.session_state.history.append(ChatMessage(role="user", content=user_input))
    st.session_state.history.append(ChatMessage(role="assistant", content=turn.reply))
    st.session_state.turn_sources.append(turn.sources)
