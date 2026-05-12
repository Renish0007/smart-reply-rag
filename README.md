# Smart Reply RAG — eTask Prototype

Turn every closed ticket into a searchable knowledge base. When a new email arrives, retrieve the top-K most semantically similar past tickets and let Claude 3.5 Sonnet draft a fresh, natural reply. A human agent reviews, edits, and sends.

## Project structure

```
Data Mining/
├── main.py                 # CLI: build index + draft reply for a sample query
├── app.py                  # Streamlit UI (browser)
├── requirements.txt
├── .env.example            # copy to .env and add your ANTHROPIC_API_KEY
├── synthetic_it_support_tickets.csv   # <-- you download this from Kaggle
├── chroma_db/              # auto-created: persistent vector store
└── src/
    ├── config.py           # env-driven config
    ├── data_loader.py      # CSV loader + intelligent column mapping
    ├── index_builder.py    # Chroma + LlamaIndex + MiniLM embeddings
    └── smart_reply.py      # retrieve top-K + Claude draft generation
```

## 15-minute setup

### 1. Download the dataset
Grab the CSV from https://www.kaggle.com/datasets/ahsanneural/synthetic-it-support-tickets
and save it in the project root as `synthetic_it_support_tickets.csv`.

### 2. Create a virtual env + install

```bash
cd "Data Mining"
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure your Anthropic API key

```bash
cp .env.example .env   # or copy manually on Windows
# open .env and paste your sk-ant-... key
```

### 4. Run the CLI demo (builds the index on first run)

```bash
python main.py
```

First run will embed all ~N tickets with MiniLM locally — expect 1–3 minutes. Subsequent runs reuse the persisted Chroma collection under `./chroma_db`.

### 5. Launch the browser UI

```bash
streamlit run app.py
```

Open http://localhost:8501, paste a new customer email, click **Draft reply**.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (one-time / nightly)"]
        CSV[synthetic_it_support_tickets.csv] --> Loader[data_loader.py<br/>detect + map columns]
        Loader --> Docs[LlamaIndex Documents<br/>text = email<br/>metadata = root_cause + resolution]
        Docs --> Embed[MiniLM-L6-v2<br/>local embeddings]
        Embed --> Chroma[(Chroma<br/>vector store)]
    end

    subgraph Runtime["Runtime (per new email)"]
        Email[New customer email] --> Retriever[Top-K<br/>semantic search]
        Chroma --> Retriever
        Retriever --> Prompt[Prompt builder<br/>email + K past<br/>tickets + root causes<br/>+ resolutions]
        Prompt --> Claude[Claude 3.5 Sonnet]
        Claude --> Draft[Draft reply]
        Retriever --> Sources[Top-K source cards]
    end

    subgraph UI["Human-in-the-loop"]
        Draft --> Review[Streamlit UI<br/>agent reviews + edits]
        Sources --> Review
        Review --> Send[📨 Send]
    end
```

## Swapping in real eTask data later

Export closed tickets to a CSV with any reasonable column names — `data_loader.detect_columns` fuzzy-matches common synonyms (`issue_description`, `customer_email`, `ticket_type`, `root_cause`, `resolution`, `agent_reply`, etc.). Drop the file in as `synthetic_it_support_tickets.csv` (or point `CSV_PATH` in `.env` at the new file), then run `python main.py --rebuild`.

## Notes for the 4-week pilot

- **Embeddings are local & free** — no API cost on retrieval.
- **Only the generation step calls Anthropic** — roughly one Claude call per new email.
- **Human always in the loop** — the UI shows the top-5 source tickets next to the draft so the agent can verify grounding before sending.
- Measure: time-to-reply, agent edit distance on the draft, CSAT. These are your pilot success metrics.
