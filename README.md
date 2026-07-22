# RAG System — LangChain + LangGraph + PGVector

A modular Retrieval-Augmented Generation system with two phases:

1. **Ingestion** — load documents, split into chunks, embed them, store in Postgres/PGVector.
2. **Query** — a LangGraph workflow (`retrieve -> generate`) that pulls the most relevant
   chunks for a question and answers with an LLM, keeping a separate chat history per
   user/session via LangGraph's checkpointer.

## Architecture

```
src/
├── config.py       # env-driven settings (DB connection, model names, chunking, top_k)
├── vectorstore.py  # single source of truth for the PGVector store + embeddings
├── ingestion.py     # load -> split -> embed -> store
├── graph.py         # LangGraph StateGraph: retrieve node -> generate node, per-user memory
└── main.py           # CLI: ingest / query / chat
```

Each user/session is tracked with a `thread_id`. LangGraph's `MemorySaver` checkpointer
keeps that session's chat history in memory so multi-turn conversations stay coherent
without any extra state-management code in the CLI or callers.

## 1. Setup

### Start PGVector via Docker

```bash
docker compose up -d
```

This starts a `pgvector/pgvector:pg16` container with a persistent volume.

### Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Configure environment

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

## 2. Ingestion phase

Ingest a single file or an entire folder (`.txt`, `.md`, `.pdf` supported):

```bash
python -m src.main ingest data/sample.txt
```

**Sample output:**

```
[ingest] Loading documents from: data/sample.txt
[ingest] Loaded 1 source document(s)
[ingest] Split into 3 chunk(s) (chunk_size=1000, overlap=150)
[ingest] Stored 3 vector(s) in collection 'rag_documents'
```

Ingest a whole directory:

```bash
python -m src.main ingest data/
```

## 3. Query phase

### One-off question

```bash
python -m src.main query "How long do I have to request a refund?"
```

**Sample output:**

```
--- Answer ---
You have 14 days from the date of purchase to request a full refund,
as long as the license key hasn't been activated on more than one
device. After that window, refunds are only granted case-by-case for
critical defects that support can't fix within 5 business days.

--- Sources used ---
[1] data/sample.txt :: Acme Software Refund Policy  Customers may request a full refund within 14 days of purchase...
[2] data/sample.txt :: After 14 days, refunds are handled on a case-by-case basis and are only granted if the produc...
```

### Multi-turn interactive chat (per-user memory)

```bash
python -m src.main chat --user alice
```

**Sample session:**

```
[chat] Session/user id: alice (type 'exit' to quit)

You: What's the refund window?
Assistant: You have 14 days from the purchase date to request a full refund...

You: And what happens if I cancel my subscription instead?
Assistant: Cancelling a subscription from the account dashboard stops future
billing, but it does not retroactively refund the current billing period,
except where required by local consumer protection law...

You: exit
```

Note how the second answer relies on the first question's context being
a different topic — the model correctly re-reads the retrieved chunks per
turn rather than reusing old context, while still remembering the
conversation as chat history for follow-up questions like "what about that
policy for enterprise customers?".

## Design notes

- **Collection isolation**: `COLLECTION_NAME` in `.env` lets you keep multiple
  independent knowledge bases in the same Postgres instance.
- **Idempotent embeddings**: swapping `EMBEDDING_MODEL` requires re-ingesting,
  since vector dimensions must match across a collection.
- **Swappable checkpointer**: `MemorySaver` (in `graph.py`) is in-memory and
  resets on restart. For production, replace it with a persistent LangGraph
  checkpointer (e.g. a Postgres-backed one) so user chat history survives
  restarts.
- **Extending loaders**: add more entries to `LOADERS_BY_EXTENSION` in
  `ingestion.py` to support additional file types (e.g. `.docx`, `.html`).
