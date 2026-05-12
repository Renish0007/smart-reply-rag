"""The core Smart Reply pipeline: retrieve top-K similar tickets,
then ask Claude to draft a fresh, human-sounding reply grounded in them.

Exposes two entry points:
- `draft_reply`  : one-shot (email-reply style) — used by main.py and app.py
- `chat_reply`   : multi-turn conversational — used by chat_app.py
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Literal, Optional
import anthropic

from llama_index.core import VectorStoreIndex

from .config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, TOP_K


@dataclass
class SimilarTicket:
    ticket_id: str
    score: float
    customer_email: str
    root_cause: str
    resolution: str


@dataclass
class SmartReply:
    draft: str
    sources: List[SimilarTicket]


SYSTEM_PROMPT = """You are a senior IT support agent drafting an email reply.
You will be given:
  1. A new customer email.
  2. The top-K most similar PAST tickets with their root cause and the resolution that worked.

Write a fresh, natural, friendly reply to the new customer. Do NOT sound canned.
Rules:
- Acknowledge the specific problem in your own words.
- Lean on the past resolutions for what ACTUALLY fixed similar issues.
- Give clear, numbered steps when there is a procedure.
- If the past tickets disagree or don't quite match, say what you'd try first and offer to escalate.
- Never invent account-specific facts.
- Sign off as "IT Support".
Return ONLY the email body — no preface, no explanation.
"""


def retrieve(index: VectorStoreIndex, query: str, top_k: int = TOP_K) -> List[SimilarTicket]:
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    results: List[SimilarTicket] = []
    for n in nodes:
        md = n.node.metadata or {}
        results.append(
            SimilarTicket(
                ticket_id=str(md.get("ticket_id", "")),
                score=float(n.score) if n.score is not None else 0.0,
                customer_email=n.node.get_content(),
                root_cause=md.get("root_cause", ""),
                resolution=md.get("resolution", ""),
            )
        )
    return results


def _format_context(similar: List[SimilarTicket]) -> str:
    blocks = []
    for i, t in enumerate(similar, 1):
        blocks.append(
            f"--- Past ticket #{i} (id={t.ticket_id}, similarity={t.score:.3f}) ---\n"
            f"CUSTOMER EMAIL:\n{t.customer_email}\n\n"
            f"ROOT CAUSE: {t.root_cause or 'n/a'}\n"
            f"RESOLUTION: {t.resolution or 'n/a'}"
        )
    return "\n\n".join(blocks)


def draft_reply(index: VectorStoreIndex, new_query: str, top_k: int = TOP_K) -> SmartReply:
    similar = retrieve(index, new_query, top_k=top_k)
    context = _format_context(similar)

    user_msg = (
        f"NEW CUSTOMER EMAIL:\n{new_query}\n\n"
        f"TOP {len(similar)} SIMILAR PAST TICKETS:\n{context}\n\n"
        f"Draft the reply now."
    )

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    draft = "".join(block.text for block in resp.content if block.type == "text").strip()
    return SmartReply(draft=draft, sources=similar)


# ---------------------------------------------------------------------------
# Multi-turn chat path (used by chat_app.py)
# ---------------------------------------------------------------------------

CHAT_SYSTEM_PROMPT = """You are a friendly, knowledgeable IT support agent chatting live with a user.
Keep replies short, natural, and conversational — this is a chat, not an email.

For every user message, you will also be given a set of PAST SIMILAR TICKETS
retrieved from the team's historical ticket archive. Treat them as reference
material showing how similar problems were actually fixed. You are NOT limited
to what they say — use your own expertise too — but lean on them when they
match the user's issue.

Guidelines:
- If the retrieved tickets clearly match, reference the fix pattern that worked.
- If they don't really match, say what you'd try first based on your own knowledge
  and offer to escalate.
- Ask one clarifying question at a time. Don't dump a numbered list of 10 steps.
- Never invent account-specific facts (IDs, prices, personal data).
- No email sign-offs, no "Subject:" lines, no "Dear user" — this is chat.
- If the user says a fix worked, confirm briefly and ask if anything else is blocking them.
"""


ChatRole = Literal["user", "assistant"]


@dataclass
class ChatMessage:
    role: ChatRole
    content: str


@dataclass
class ChatTurn:
    """The result of a single assistant turn in the chat loop."""
    reply: str
    sources: List[SimilarTicket] = field(default_factory=list)
    retrieval_query: str = ""


def _retrieval_query_from_history(history: List[ChatMessage], latest_user_msg: str) -> str:
    """Use the last few user turns (plus the new one) as the retrieval query
    so a short follow-up like "still broken" still gets sensible matches."""
    recent_user_turns = [m.content for m in history if m.role == "user"][-2:]
    parts = recent_user_turns + [latest_user_msg]
    return "\n".join(p.strip() for p in parts if p.strip())


def chat_reply(
    index: VectorStoreIndex,
    history: List[ChatMessage],
    user_message: str,
    top_k: int = TOP_K,
) -> ChatTurn:
    """One assistant turn in a multi-turn chat.

    - `history` is all prior turns (does NOT include the new `user_message`).
    - Retrieval is done every turn using the last ~2 user turns as the query.
    - The full conversation history is passed to Claude so it can follow up
      naturally instead of restarting each turn.
    """
    retrieval_query = _retrieval_query_from_history(history, user_message)
    similar = retrieve(index, retrieval_query, top_k=top_k)
    context = _format_context(similar)

    # Build Anthropic messages list: history first, then the latest user turn
    # with retrieved context appended so Claude sees both the raw question AND
    # the grounding tickets. Historical turns stay clean (no context dump) to
    # keep token usage bounded.
    messages = [{"role": m.role, "content": m.content} for m in history]
    messages.append({
        "role": "user",
        "content": (
            f"{user_message}\n\n"
            f"[Retrieved similar past tickets — reference only, do not quote verbatim]\n"
            f"{context}"
        ),
    })

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=700,
        system=CHAT_SYSTEM_PROMPT,
        messages=messages,
    )
    reply = "".join(block.text for block in resp.content if block.type == "text").strip()
    return ChatTurn(reply=reply, sources=similar, retrieval_query=retrieval_query)
