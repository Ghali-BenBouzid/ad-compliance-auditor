# Warden - design

**Date:** 2026-07-04
**Status:** approved (brainstorm)

## Summary

Warden is a RAG agent that audits video content for regulatory/brand compliance.
It downloads a video, extracts its transcript (and optionally on-screen text via OCR), retrieves the relevant compliance rules from a vector store, and uses an LLM to produce a PASS/FAIL report listing any violations.

This project currently exists but is Azure-locked (Azure OpenAI, Azure AI Search, Azure Video Indexer, Azure Monitor).
The goal of this work is twofold and the two goals reinforce each other:

1. **Make it provider-agnostic** - de-Azure the code behind swappable adapters, with a **local & free default stack**, so it no longer requires paid Azure infra.
2. **Make it demo-worthy for recruiters** - a clickable live demo link in the README, backed by a strong README. The free local stack is what makes a free, always-on demo link possible.

The project is being renamed from `azure-compliance-agent` to **Warden**.

## Decisions locked during brainstorm

- **Name:** Warden.
- **Architecture:** provider-agnostic with adapters. Local & free by default, cloud opt-in.
- **Live demo:** cached demo mode on Streamlit Community Cloud (free), plus a bring-your-own-key path for live runs.
- **Default LLM:** OpenAI `gpt-4o-mini`. **Default embeddings:** OpenAI `text-embedding-3-small`.
- **Default transcript/OCR:** local `whisper + easyocr` (free, gives both transcript and on-screen-text OCR - full parity with Azure Video Indexer). Heavy (pulls in torch), accepted for local use.
- **Observability:** keep LangSmith (env-gated, provider-agnostic). Kept deliberately as a portfolio selling point. Azure Monitor removed.
- **Hosting nuance:** Whisper+easyOCR will not run on free Streamlit Cloud (~1GB RAM, no GPU). The deployed demo therefore sets `TRANSCRIPT_PROVIDER=youtube` (lightweight `youtube-transcript-api`) for its live path; the cached demo path needs no compute at all. This is itself a demonstration of the swappable seam.

## Architecture

Same pipeline as today, unchanged in shape:

```
video_url -> [indexer node] -> transcript + ocr_text + metadata -> [auditor node] -> PASS/FAIL report
```

The LangGraph workflow (`START -> indexer -> auditor -> END`) and the state schema stay as they are.
What changes is that the three Azure-locked seams become swappable behind a thin adapter/config layer.

### The four seams

| Seam | Default (free) | Optional backends | Mechanism |
|---|---|---|---|
| LLM chat | `openai:gpt-4o-mini` | Gemini, Azure, any LangChain-supported | LangChain built-in `init_chat_model("provider:model")` - no custom factory |
| Embeddings | `openai:text-embedding-3-small` | Azure, any | LangChain built-in `init_embeddings("provider:model")` |
| Vector store | Chroma (local, persisted to disk) | Azure AI Search; Pinecone/Vertex Vector Search | small `get_vector_store()` factory keyed on `VECTOR_STORE` env |
| Transcript / OCR | `whisper + easyocr` (local, free, transcript + OCR) | `youtube-transcript-api` (light, no OCR); Azure Video Indexer; GCP Video Intelligence + Speech-to-Text | `TranscriptProvider` interface keyed on `TRANSCRIPT_PROVIDER` env |

Two seams (LLM, embeddings) need no custom adapter - LangChain's `init_chat_model` / `init_embeddings` already instantiate any provider from a `provider:model` string.
Two seams (vector store, transcript) get a small factory each, because construction differs by backend even though the runtime interface (LangChain `VectorStore`, and our `TranscriptProvider`) is uniform.

### TranscriptProvider interface

```python
class TranscriptProvider(Protocol):
    def get_insights(self, video_url: str) -> dict:
        """Returns {"transcript": str, "ocr_text": list[str], "video_metadata": dict}."""
```

- **Local default (`local`):** downloads the video via yt-dlp (already a dependency), transcribes the audio with Whisper (`faster-whisper`, small model), and runs easyOCR over sampled frames for on-screen text. Returns transcript + `ocr_text` + `video_metadata`. Free, full parity with Azure VI. Heavy: pulls in torch and downloads models on first run.
  `ponytail:` model size / frame-sampling rate are the tuning knobs; default to a small Whisper model and coarse frame sampling, raise if accuracy matters.
- **`youtube` (light):** `youtube-transcript-api`. Returns transcript + `video_metadata`; `ocr_text` is `[]`. No download, no torch. This is the provider the hosted Streamlit demo uses for its live path. The auditor already tolerates empty `ocr_text`.
- **`azure` (optional cloud):** the existing `VideoIndexerService`, refactored to implement this interface. Full transcript + OCR.

The current `video_indexer.py` becomes the `azure` implementation; the new `local` (whisper+easyocr) implementation is the default.

### Adding a cloud provider (design intent)

The seams are designed so a new cloud backend is a contained change:

- **LLM / embeddings:** config only. Set `LLM_MODEL=azure_openai:...` or `google_vertexai:gemini-...` etc. No code - `init_chat_model` / `init_embeddings` resolve the provider from the string.
- **Vector store:** add one branch to `get_vector_store()` constructing the cloud store (Azure AI Search, Pinecone, Vertex Vector Search). Downstream code only uses the uniform LangChain `VectorStore` interface, so nothing else changes.
- **Transcript/OCR:** add one class implementing `TranscriptProvider.get_insights()` (e.g. GCP Video Intelligence + Speech-to-Text) and register it in the factory. Isolated from the rest of the pipeline.

The retained Azure Video Indexer implementation serves as the worked example of adding a cloud provider. This is documented in the README as a selling point.

### Configuration

A single `config.py` (or a small settings object) reads environment variables and drives the factories:

- `LLM_MODEL` (default `openai:gpt-4o-mini`)
- `EMBEDDINGS_MODEL` (default `openai:text-embedding-3-small`)
- `VECTOR_STORE` (default `chroma`; `azure` optional)
- `TRANSCRIPT_PROVIDER` (default `local` = whisper+easyocr; `youtube` light, `azure` optional. Hosted demo overrides to `youtube`.)
- Provider keys: `OPENAI_API_KEY`, and the Azure/Google keys only when those backends are selected.
- LangSmith: `LANGCHAIN_TRACING_V2`, `LANGSMITH_API_KEY` (optional - tracing is off if unset).

A committed `.env.example` documents all of these. The default configuration requires only `OPENAI_API_KEY`.

### Observability

LangSmith tracing is automatic when its env vars are set - no code required in the pipeline.
`telemetry.py` is reduced from the Azure Monitor setup to a tiny helper that logs at startup whether tracing is enabled (for operator clarity), and the Azure Monitor dependency is removed.

## The live demo (`app.py`, Streamlit)

- A Streamlit app deployed free on Streamlit Community Cloud. A badge + link go at the top of the README.
- **Landing state:** a "See a sample audit" button that loads a pre-computed result from `demo/sample_audit.json` and renders it instantly. No API key, no cost, cannot break - this is the first thing a recruiter sees.
- **Live path:** a YouTube URL field + an optional "your own OpenAI API key" field. When both are supplied, it runs the real pipeline (local stack: youtube-transcript-api + Chroma + the supplied key) and renders the live result in the same format as the cached one.
- The rendering (report, status pill, violations table) is shared between cached and live results.

`demo/sample_audit.json` is generated once from a real run against the sample video and committed, so the demo is deterministic.

## Bug fixes (correctness, on the happy path)

Found while reading the current code; all real, all fixed as part of this work:

- `nodes.py:41` `if "youtube.com" or "youtu.be" in video_url:` - always truthy; fix to a proper membership check.
- `nodes.py:162` auditor reads `audit_data.get("final_status")` but the prompt instructs the LLM to emit `status` - mismatch makes the audit always default to `FAIL`. Align the key.
- `nodes.py:168` `if response in locals()` - should be `"response" in locals()`; currently masks the real error in the except branch.
- Prompt typos: `trancript` -> `transcript`, `ON-SCREN-TEXT` -> `ON-SCREEN-TEXT`.

## Cleanup

- Remove unused dependencies: `firecrawl-py`, `pandas`, `psycopg2-binary`, `redis`, `sqlalchemy`, `azure-storage-blob`, `azure-monitor-opentelemetry`, `opentelemetry-instrumentation-fastapi`.
  Keep: `langchain`, `langgraph`, `langchain-openai`, `langsmith`, `chromadb`, `yt-dlp`, `fastapi`, `uvicorn`, `streamlit`, `pypdf`, `python-dotenv`, `pydantic`, `requests`.
  Add: `faster-whisper`, `easyocr` (default local transcript+OCR), `youtube-transcript-api` (light provider / demo host), `opencv-python-headless` (frame sampling for easyOCR).
  Azure packages (`azure-identity`, `azure-search-documents`) move to an optional extra so the default install stays lean. The heavy local stack (`faster-whisper`, `easyocr`, `opencv-python-headless`) is a candidate for its own extra too, so the demo host can install a light subset; decide during planning.
- Rename package `azure-compliance-agent` -> `warden` in `pyproject.toml`.
- GitHub repo rename `ad-conpliance-auditor` -> `warden`: left to the user, or done on request (not automatic).

## README (the recruiter-facing deliverable)

- Live-demo badge + link at the very top.
- One-line pitch + a short "what it does".
- Mermaid architecture diagram of the pipeline and the swappable seams.
- A GIF or screenshots of the app.
- "How it works" (LangGraph nodes, RAG retrieval, PASS/FAIL output).
- "Provider-agnostic by design" section showing the adapter table and how to switch backends via env.
- Observability section (LangSmith).
- Quickstart: `uv sync`, set `OPENAI_API_KEY`, `index_documents`, run.

## Out of scope

- Non-YouTube video sources.
- Auth, multi-user, persistence beyond the local Chroma store.
- Better compliance source documents (the user will revisit these separately).

## Testing

- One runnable self-check per non-trivial new unit: the vector-store factory and the transcript factory (assert the right provider class is returned per env value). Assert-based, no framework beyond what's present.
- The auditor JSON-parsing fix gets a small test asserting a `status: PASS` LLM response maps to `final_status == "PASS"` (guards the `final_status`/`status` bug from regressing).
- The `youtube` provider gets a light test (mocked API response → correct `get_insights` shape). The heavy `local` provider is validated by the manual E2E rather than a unit test (torch/model download is too heavy for a self-check).
- Manual E2E: run the local default stack (whisper+easyocr) against the sample video end-to-end before generating `demo/sample_audit.json`.
