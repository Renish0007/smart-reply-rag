"""Runtime configuration for the Codex Smart Reply RAG project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
PARENT_PROJECT_DIR = PROJECT_DIR.parent


def _merged_env() -> dict[str, str]:
    """Merge env values while keeping this rewrite isolated from the old app.

    The parent project may already have a useful Anthropic key. We borrow only
    Anthropic settings from it, then let this folder's `.env` and real process
    environment override everything.
    """
    parent = dotenv_values(PARENT_PROJECT_DIR / ".env")
    local = dotenv_values(PROJECT_DIR / ".env")
    values: dict[str, str] = {}

    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"):
        value = parent.get(key)
        if value is not None:
            values[key] = str(value)

    values.update({key: str(value) for key, value in local.items() if value is not None})
    values.update(os.environ)
    return values


def _path_from_env(values: dict[str, str], name: str, default: str) -> Path:
    value = values.get(name, default)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    data_path: Path
    extra_data_path: Path | None
    chroma_dir: Path
    collection_name: str
    embed_model: str
    top_k: int
    sample_size: int
    batch_size: int
    anthropic_api_key: str
    anthropic_model: str

    @property
    def has_anthropic_key(self) -> bool:
        return bool(self.anthropic_api_key.strip())


def get_settings() -> Settings:
    values = _merged_env()

    extra_value = values.get("EXTRA_DATA_PATH", "../curated_tickets.csv").strip()
    extra_path = _path_from_env(values, "EXTRA_DATA_PATH", "../curated_tickets.csv") if extra_value else None

    return Settings(
        data_path=_path_from_env(values, "DATA_PATH", "../synthetic_it_support_tickets.csv"),
        extra_data_path=extra_path,
        chroma_dir=_path_from_env(values, "CHROMA_DIR", "./chroma_db"),
        collection_name=values.get("COLLECTION_NAME", "codex_support_tickets"),
        embed_model=values.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        top_k=int(values.get("TOP_K", "5")),
        sample_size=int(values.get("SAMPLE_SIZE", "2500")),
        batch_size=int(values.get("BATCH_SIZE", "128")),
        anthropic_api_key=values.get("ANTHROPIC_API_KEY", ""),
        anthropic_model=values.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
    )
