# 🛡️ Warden

Warden is a provider-agnostic RAG agent that audits video content for regulatory and brand compliance.

**[▶ Live demo - coming soon](#)**  <!-- replace with Streamlit Cloud URL after deploy -->

![Warden demo](docs/assets/demo.gif)
<!-- placeholder: record a short demo GIF and drop it at docs/assets/demo.gif -->

## What it does

Warden takes a YouTube URL, extracts the transcript and any on-screen text (OCR), and checks the content against a set of compliance rules stored in a vector database.
It returns a PASS/FAIL verdict backed by the specific rules that were violated, so a human reviewer can act on it directly instead of re-watching the video.

## Architecture

Warden runs as a two-node LangGraph workflow.
The indexer node extracts insights from the video, the auditor node retrieves matching rules and asks an LLM for a verdict.

```mermaid
flowchart LR
    U[YouTube URL] --> I[Indexer node]
    I -->|transcript + OCR| A[Auditor node]
    KB[(Compliance rules\nvector store)] --> A
    A --> R[PASS/FAIL report]
    subgraph Swappable seams
      T1[Transcript: local / youtube / azure]
      V1[Vector store: chroma / azure]
      L1[LLM+embeddings: openai / gemini / azure]
    end
```

## Provider-agnostic by design

Every external dependency sits behind a seam.
Switching LLM or embeddings provider is a one-line env change, no code touched.
Switching vector store or transcript source means adding one small class, not rewriting the pipeline.

| Seam | Default (free/local) | Optional | How to switch |
|---|---|---|---|
| LLM chat | `openai:gpt-4o-mini` | Gemini, Azure, OpenRouter, any LangChain provider | env `LLM_MODEL=provider:model` (no code) |
| Embeddings | `openai:text-embedding-3-small` | Azure, local/free HuggingFace, any | env `EMBEDDINGS_MODEL` (no code) |
| Vector store | Chroma (local, persisted to `.chroma`) | Azure AI Search | env `VECTOR_STORE=chroma\|azure` |
| Transcript/OCR | `local` = faster-whisper + easyOCR (transcript + OCR) | `youtube` (light, no OCR); `azure` (Azure Video Indexer) | env `TRANSCRIPT_PROVIDER=local\|youtube\|azure` |

OpenRouter is supported as an LLM chat provider: set `LLM_MODEL=openrouter:<model>` (for example `openrouter:openai/gpt-4o-mini`) and `OPENROUTER_API_KEY`.
OpenRouter is chat-only and has no embeddings endpoint, so embeddings still need a separate provider.
For embeddings without any API key, set `EMBEDDINGS_MODEL=huggingface:<model>` (for example `huggingface:sentence-transformers/all-MiniLM-L6-v2`) to run a local sentence-transformers model on-device.

## Adding a cloud provider

- **LLM or embeddings**: change the env string (`LLM_MODEL` / `EMBEDDINGS_MODEL`). LangChain's `init_chat_model` / `init_embeddings` resolve the provider, no code change.
  OpenRouter chat and local HuggingFace embeddings are handled by two small routing branches in `get_llm()` / `get_embeddings()` in `backend/src/providers.py`, since OpenRouter needs a custom base URL and HuggingFace embeddings bypass LangChain's provider registry.
- **Vector store**: add one branch to `get_vector_store()` in `backend/src/providers.py`.
- **Transcript/OCR**: implement `TranscriptProvider.get_insights()` in a new class and register it in `backend/src/transcript/__init__.py`.
  The retained Azure Video Indexer implementation (`backend/src/transcript/azure.py`) is the worked example to copy from.

## Observability

Tracing is powered by LangSmith and is entirely env-gated, off by default.
Set `LANGCHAIN_TRACING_V2=true` and `LANGSMITH_API_KEY` to capture every graph run, no code change required.

## Quickstart

```bash
uv sync
cp .env.example .env   # add OPENAI_API_KEY
python backend/scripts/index_documents.py
python main.py                 # CLI
streamlit run app.py           # UI
uvicorn backend.src.api.server:app --reload   # API
```

## Tech stack

Python, LangGraph, LangChain, Chroma, FastAPI, Streamlit, faster-whisper, easyOCR, LangSmith.
