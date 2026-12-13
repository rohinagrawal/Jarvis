# Jarvis

An agentic RAG (Retrieval-Augmented Generation) personal assistant, built from first principles in Python to understand GenAI systems end to end.

The goal is not just a working assistant, but one where every design choice (chunk size, retrieval strategy, agent flow) is made deliberately and can be defended, rather than inherited from a framework's defaults.

> **Status:** Work in progress. See [Roadmap](#roadmap) for what is built and what is planned.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (write path)"]
        D["LEARN.md"] --> C["Chunker<br/>(Phase 1)"] --> E["Gemini embeddings<br/>(Phase 2)"] --> Q[("Qdrant<br/>(Phase 2)")]
    end
    subgraph Answer["Answering (read path)"]
        U["Question"] --> G["Guardrail<br/>(Phase 7)"] --> A["LangGraph agent<br/>+ memory<br/>(Phases 5–6)"]
        A --> R["Hybrid search + rerank<br/>(Phase 3)"]
        R --> L["Gemini answer<br/>with citations<br/>(Phase 4)"]
        L --> OUT["Answer"]
    end
    Q --> R
    EV["Eval set (Phase 8)"] -. "runs against" .-> Answer
```

Chunking is hierarchical (`##` headings → paragraphs → word-window cuts). Retrieval is hybrid (BM25 + dense) with cross-encoder reranking. The agent has tools, short-term memory and a human-in-the-loop guardrail.

## Roadmap

| Phase | Component | Status |
|---|---|---|
| 0 | Setup: environment, LLM provider (Gemini), first API call | ✅ Done |
| 1 | Corpus & hierarchical chunking | ✅ Done |
| 2 | Embeddings + vector store | ⏳ Planned |
| 3 | Hybrid search (BM25 + dense) + reranking | ⏳ Planned |
| 4 | Basic RAG loop | ⏳ Planned |
| 5 | Agent loop in LangGraph with 2-3 tools | ⏳ Planned |
| 6 | Memory (short-term) | ⏳ Planned |
| 7 | Guardrail: human confirmation before side-effecting actions | ⏳ Planned |
| 8 | Evaluation set (10-15 queries) | ⏳ Planned |
| 9 | Polish | ⏳ Planned |

## Design decisions

Every non-trivial decision is recorded with its reasoning and the alternatives rejected, and every failure with its root cause, in the **Decisions Log** and **Failure Log** in [BUILD_GUIDE.md](BUILD_GUIDE.md).

Highlights so far:
- **Chunking:** recursive/hierarchical split on `##` headers, then paragraphs, then a hard word-limit cut (300 words, 100-word overlap at hard cuts only, since header boundaries are already deliberate topic boundaries). Each chunk carries its `##` heading so it makes sense on its own. `###` subheadings are deliberately not boundaries, which is a known trade-off.
- **LLM provider:** Google Gemini, after GitHub Models (the first choice) turned out to be retired mid-build.

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- Google Gemini API (`google-genai`)
- Planned: a vector database, BM25, a cross-encoder reranker, LangGraph

## Getting started

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/), and a [Gemini API key](https://aistudio.google.com/apikey).

1. Clone the repo and install dependencies:
   ```bash
   git clone https://github.com/rohinagrawal/Jarvis.git
   cd Jarvis
   uv sync
   ```
2. Create a `dev.env` file in the project root (it is git-ignored):
   ```
   GEMINI_API_KEY=your-key-here
   ```
3. Run:
   ```bash
   uv run python main.py
   ```

## Repository layout

| Path | Purpose |
|---|---|
| `Jarvis/Chunking/` | Phase 1: Markdown chunker (`tasks.py`), limits (`constants.py`), helpers (`utils.py`) |
| `Jarvis/LLM/` | LLM provider calls (Gemini; a retired GitHub Models call kept as a documented dead-end) |
| `main.py` | Entry point (currently chunks `LEARN.md` and prints a per-chunk summary) |
| `BUILD_GUIDE.md` | Phase-by-phase build plan, Decisions Log and Failure Log |
| `VISUALS.md` | Mermaid diagrams, memory hooks and video/interactive links for every `LEARN.md` section (kept separate so the corpus stays clean) |
| `LEARN.md` | GenAI concept notes (foundations to production patterns: KV cache, MoE, HyDE, ColBERT, prompt-injection types, PII redaction, calibration, saga/CQRS and more); also the corpus Jarvis retrieves over. The **Topic coverage map** in `BUILD_GUIDE.md` shows which topics the build practises |

## License

[MIT](LICENSE)
