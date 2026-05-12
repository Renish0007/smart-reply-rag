"""Draft generation grounded in retrieved tickets."""

from __future__ import annotations

from dataclasses import dataclass

import anthropic

from .config import Settings
from .retrieval import TicketMatch, retrieve


SYSTEM_PROMPT = """You are a senior IT support agent helping another agent draft a reply.
Use the retrieved historical tickets as evidence for likely fixes, but do not copy them verbatim.

Rules:
- Acknowledge the user's specific issue in natural language.
- Do not claim you reset, changed, escalated, refunded, or verified anything unless the new message says that already happened.
- Phrase account-side work as actions the support agent should take or offer to do after verification.
- If the match is weak, say what to check first and invite escalation.
- Prefer short paragraphs and concise numbered steps when useful.
- Return only the customer-facing reply body.
"""


@dataclass(frozen=True)
class DraftResult:
    draft: str
    matches: list[TicketMatch]
    used_model: bool


def format_sources(matches: list[TicketMatch]) -> str:
    blocks = []
    for match in matches:
        blocks.append(
            "\n".join(
                [
                    f"Past ticket #{match.rank}: {match.ticket_id} ({match.score:.3f})",
                    f"Source: {match.source_file}",
                    f"Customer issue: {match.customer_email}",
                    f"Issue type: {match.root_cause or 'n/a'}",
                    f"Product area: {match.product_area or 'n/a'}",
                    f"Resolution that worked: {match.resolution or 'n/a'}",
                    f"First reply: {match.agent_first_reply or 'n/a'}",
                ]
            )
        )
    return "\n\n".join(blocks)


def fallback_brief(query: str, matches: list[TicketMatch]) -> str:
    if not matches:
        return "No similar tickets were found. Start with triage, collect the exact error, environment, and recent changes, then escalate if the impact is urgent."

    top = matches[0]
    lines = [
        "Retrieval-only support brief",
        "",
        f"User issue: {query.strip()}",
        f"Closest known pattern: {top.root_cause or top.product_area or 'similar support issue'}",
        f"Best matching prior fix: {top.resolution or 'No resolution text was captured.'}",
    ]

    if len(matches) > 1:
        supporting = [
            match.resolution
            for match in matches[1:3]
            if match.resolution and match.resolution != top.resolution
        ]
        if supporting:
            lines.extend(["", "Other useful fixes seen before:"])
            lines.extend(f"- {fix}" for fix in supporting)

    lines.extend(
        [
            "",
            "Suggested customer-facing reply:",
            "Thanks for the details. This looks similar to issues we have resolved before. I would like to verify a couple of details, then try the fix path that worked on those prior cases.",
        ]
    )
    return "\n".join(lines)


def draft_reply(settings: Settings, query: str, top_k: int | None = None) -> DraftResult:
    matches = retrieve(settings, query, top_k=top_k)

    if not settings.has_anthropic_key:
        return DraftResult(draft=fallback_brief(query, matches), matches=matches, used_model=False)

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    user_content = (
        f"NEW CUSTOMER MESSAGE:\n{query.strip()}\n\n"
        f"RETRIEVED HISTORICAL TICKETS:\n{format_sources(matches)}\n\n"
        "Draft the reply now."
    )
    response = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    draft = "".join(block.text for block in response.content if block.type == "text").strip()
    return DraftResult(draft=draft, matches=matches, used_model=True)

