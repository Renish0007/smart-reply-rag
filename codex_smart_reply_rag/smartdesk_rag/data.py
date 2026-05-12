"""CSV normalization for support-ticket retrieval."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


EMAIL_CANDIDATES = [
    "initial_message",
    "customer_email",
    "issue_description",
    "query_text",
    "first_message",
    "message",
    "description",
    "ticket_description",
    "body",
    "subject",
]

ROOT_CAUSE_CANDIDATES = [
    "issue_type",
    "root_cause",
    "ticket_type",
    "category",
    "type",
    "problem_category",
    "product_area",
    "tags",
]

RESOLUTION_CANDIDATES = [
    "resolution_summary",
    "resolution",
    "solution",
    "agent_reply",
    "response",
    "answer",
    "resolution_notes",
    "fix",
]

FIRST_REPLY_CANDIDATES = [
    "agent_first_reply",
    "first_reply",
    "agent_reply",
    "initial_response",
]

PRODUCT_CANDIDATES = ["product_area", "product", "service", "system", "app"]
PRIORITY_CANDIDATES = ["priority", "severity", "urgency"]


@dataclass(frozen=True)
class TicketRecord:
    doc_id: str
    ticket_id: str
    source_file: str
    customer_email: str
    root_cause: str = ""
    resolution: str = ""
    agent_first_reply: str = ""
    product_area: str = ""
    priority: str = ""

    @property
    def text_for_embedding(self) -> str:
        parts = [
            ("Customer issue", self.customer_email),
            ("Product area", self.product_area),
            ("Issue type", self.root_cause),
            ("Resolution that worked", self.resolution),
            ("First agent reply", self.agent_first_reply),
        ]
        return "\n".join(f"{label}: {value}" for label, value in parts if value)

    @property
    def metadata(self) -> dict[str, str]:
        return {
            "ticket_id": self.ticket_id,
            "source_file": self.source_file,
            "customer_email": self.customer_email,
            "root_cause": self.root_cause,
            "resolution": self.resolution,
            "agent_first_reply": self.agent_first_reply,
            "product_area": self.product_area,
            "priority": self.priority,
        }


def _pick(columns: Iterable[str], candidates: list[str]) -> str | None:
    cols = list(columns)
    lower_to_original = {col.lower(): col for col in cols}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    for candidate in candidates:
        for col in cols:
            if candidate in col.lower():
                return col
    return None


def _cell(row: pd.Series, column: str | None) -> str:
    if not column:
        return ""
    value = row.get(column, "")
    if pd.isna(value):
        return ""
    return str(value).strip()


def _stable_doc_id(source_file: str, ticket_id: str, customer_email: str) -> str:
    if ticket_id:
        clean_ticket_id = "".join(ch if ch.isalnum() or ch in "-_:" else "_" for ch in ticket_id)
        return f"{Path(source_file).stem}:{clean_ticket_id}"
    digest = hashlib.sha1(customer_email.encode("utf-8")).hexdigest()[:16]
    return f"{Path(source_file).stem}:row:{digest}"


def load_records(csv_paths: Iterable[Path], sample_size: int = 0) -> list[TicketRecord]:
    records: list[TicketRecord] = []

    for csv_path in csv_paths:
        if not csv_path or not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if sample_size and sample_size > 0 and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

        mapping = {
            "email": _pick(df.columns, EMAIL_CANDIDATES),
            "root_cause": _pick(df.columns, ROOT_CAUSE_CANDIDATES),
            "resolution": _pick(df.columns, RESOLUTION_CANDIDATES),
            "agent_first_reply": _pick(df.columns, FIRST_REPLY_CANDIDATES),
            "product_area": _pick(df.columns, PRODUCT_CANDIDATES),
            "priority": _pick(df.columns, PRIORITY_CANDIDATES),
        }
        if mapping["email"] is None:
            raise ValueError(f"No customer-issue column found in {csv_path}. Columns: {list(df.columns)}")

        for idx, row in df.iterrows():
            customer_email = _cell(row, mapping["email"])
            if not customer_email:
                continue
            ticket_id = _cell(row, "ticket_id") or str(idx)
            source_file = csv_path.name
            records.append(
                TicketRecord(
                    doc_id=_stable_doc_id(source_file, ticket_id, customer_email),
                    ticket_id=ticket_id,
                    source_file=source_file,
                    customer_email=customer_email,
                    root_cause=_cell(row, mapping["root_cause"]),
                    resolution=_cell(row, mapping["resolution"]),
                    agent_first_reply=_cell(row, mapping["agent_first_reply"]),
                    product_area=_cell(row, mapping["product_area"]),
                    priority=_cell(row, mapping["priority"]),
                )
            )

    deduped: dict[str, TicketRecord] = {}
    for record in records:
        deduped[record.doc_id] = record
    return list(deduped.values())

