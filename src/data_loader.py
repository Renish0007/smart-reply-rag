"""Load the Kaggle CSV and intelligently map columns.

The Kaggle dataset has column names that may vary. We normalize to three
logical fields: customer_email, root_cause, resolution.
"""
from __future__ import annotations
import pandas as pd
from typing import Dict, List
from llama_index.core import Document

# Candidate column names ordered by preference
EMAIL_CANDIDATES = [
    "initial_message", "customer_email", "issue_description", "query_text",
    "first_message", "message", "description", "ticket_description",
    "body", "subject",
]
ROOT_CAUSE_CANDIDATES = [
    "root_cause", "issue_type", "ticket_type", "category", "type",
    "problem_category", "product_area", "tags",
]
RESOLUTION_CANDIDATES = [
    "resolution", "solution", "agent_reply", "response", "answer",
    "resolution_notes", "fix", "resolution_summary",
]


def _pick(columns: List[str], candidates: List[str]) -> str | None:
    low = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in low:
            return low[cand]
    # fuzzy contains match
    for cand in candidates:
        for c in columns:
            if cand in c.lower():
                return c
    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, str]:
    cols = list(df.columns)
    mapping = {
        "email": _pick(cols, EMAIL_CANDIDATES),
        "root_cause": _pick(cols, ROOT_CAUSE_CANDIDATES),
        "resolution": _pick(cols, RESOLUTION_CANDIDATES),
    }
    if mapping["email"] is None:
        raise ValueError(
            f"Could not find a customer-email-like column. Columns found: {cols}"
        )
    return mapping


def load_tickets(csv_path: str) -> tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_csv(csv_path)
    mapping = detect_columns(df)
    print(f"[data_loader] Column mapping: {mapping}")
    print(f"[data_loader] Loaded {len(df)} tickets from {csv_path}")
    return df, mapping


def to_documents(df: pd.DataFrame, mapping: Dict[str, str]) -> List[Document]:
    """Turn each ticket row into a LlamaIndex Document.

    We embed the customer email (that is what a new query will look like),
    and stash root_cause + resolution in metadata so we can show them to
    the agent and feed them to the LLM at generation time.
    """
    docs: List[Document] = []
    em = mapping["email"]
    rc = mapping.get("root_cause")
    rs = mapping.get("resolution")

    for idx, row in df.iterrows():
        email_text = str(row.get(em, "") or "").strip()
        if not email_text:
            continue
        root_cause = str(row.get(rc, "") or "").strip() if rc else ""
        resolution = str(row.get(rs, "") or "").strip() if rs else ""

        metadata = {
            "ticket_id": str(row.get("ticket_id", idx)),
            "root_cause": root_cause,
            "resolution": resolution,
        }
        docs.append(Document(text=email_text, metadata=metadata))
    print(f"[data_loader] Built {len(docs)} documents")
    return docs
