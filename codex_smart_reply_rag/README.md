# Codex Smart Reply RAG

This is a cleaner, Codex-owned rebuild of the older eTask support-ticket RAG prototype.
It keeps the useful idea from the original project, but makes the workflow easier to
inspect, rebuild, and run without mutating the old files.

## What is improved

- Uses a small package structure instead of putting most behavior in app scripts.
- Talks to Chroma directly, which removes the LlamaIndex layer for this prototype.
- Loads both the synthetic ticket CSV and the curated ticket CSV by default.
- Uses stable document IDs so rebuilds and upserts are predictable.
- Provides retrieval-only behavior when no Anthropic API key is configured.
- Uses a stricter generation prompt that avoids claiming account actions were already taken.
- Gives agents a source-grounded answer plus the exact tickets used for grounding.

## Folder layout

```text
codex_smart_reply_rag/
├── app.py                         # Streamlit UI
├── requirements.txt
├── .env.example
└── smartdesk_rag/
    ├── cli.py                     # python -m smartdesk_rag ...
    ├── config.py                  # env + paths
    ├── data.py                    # CSV normalization
    ├── generation.py              # Anthropic/fallback drafting
    ├── retrieval.py               # query/search helpers
    └── store.py                   # Chroma + embeddings
```

## Quick start

From this folder:

```powershell
cd "C:\Users\getri\Projects\Data Mining\codex_smart_reply_rag"
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Then edit `.env` if needed. By default it reads the parent project's data files:

```text
DATA_PATH=../synthetic_it_support_tickets.csv
EXTRA_DATA_PATH=../curated_tickets.csv
SAMPLE_SIZE=2500
```

`SAMPLE_SIZE` keeps the inherited synthetic CSV from turning a quick prototype
build into a long full-corpus indexing job. Set it to `0` when you deliberately
want the entire CSV.

Build the local vector store:

```powershell
python -m smartdesk_rag build --rebuild
```

Ask a question from the CLI:

```powershell
python -m smartdesk_rag ask --query "My VPN keeps dropping every 10 minutes after a Windows update."
```

Launch the app:

```powershell
streamlit run app.py
```

## Notes

The app works best with an Anthropic key, but retrieval is useful without one.
If `ANTHROPIC_API_KEY` is missing, the tool returns a concise source-grounded
support brief instead of calling a model.
