# GPTeacher — Weaviate RAG Skeleton

This repository contains a reference implementation for a Retrieval-Augmented Generation (RAG) pipeline built around **Weaviate**, **FastAPI**, and **Markdown + LaTeX**-friendly outputs. It is tuned for ingesting textbook-style PDFs, extracting both prose and formulas (via Pix2Tex), and serving grounded answers that always cite their sources.

---

## Features at a Glance

- **Docker Compose** setup for Weaviate with the `text2vec-transformers` module (`BAAI/bge-m3`).
- Structured Weaviate schema with `Book` and `Chunk` classes (chunk-level hybrid retrieval).
- PDF ingestion script (`src/ingest_pdf.py`) that extracts text, images, and formulas (Pix2Tex) and syncs them to Weaviate.
- Hybrid search orchestration in `src/rag_graph.py` that returns Markdown context with `$$...$$` for rendered equations.
- FastAPI app (`src/api.py`) exposing `/ask`, which answers exclusively with cited excerpts and a normalized list of sources.
- Optional vLLM integration hook for generative post-processing (see below).

---

## Quickstart

> **Prereqs**: Python 3.10+, Docker, and (optionally) an NVIDIA GPU with CUDA drivers if you plan to accelerate Weaviate’s transformers module or Pix2Tex.

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start Weaviate and the transformer service**
   ```bash
   docker compose up -d
   ```

4. **Initialize the Weaviate schema**
   ```bash
   python -m src.weaviate_client --init
   ```

5. **Ingest a PDF**
   ```bash
   python -m src.ingest_pdf \
       --book /path/to/your.pdf \
       --book-id algebra-7 \
       --grade 7 \
       --subject mathematics
   ```

6. *(Optional)* **Launch an inference endpoint for generation**  
   See the `vLLM` section below for guidance if you want to plug in a hosted or local LLM.

7. **Run the API**
   ```bash
   uvicorn src.api:app --reload
   ```

8. **Ask a grounded question**
   ```bash
   curl -X POST http://localhost:8000/ask \
        -H "Content-Type: application/json" \
        -d '{"question": "Что такое квадратное уравнение?", "book_id": "algebra-7"}'
   ```

---

## Configuration

Environment variables can be supplied through a `.env` file or the shell. Key settings:

| Variable | Description | Default |
| --- | --- | --- |
| `RAG_WEAVIATE_URL` | Weaviate endpoint | `http://localhost:8080` |
| `RAG_WEAVIATE_API_KEY` | API key (if auth enabled) | unset |
| `RAG_CHUNK_SIZE` | Character target per chunk | `1200` |
| `RAG_CHUNK_OVERLAP` | Overlap between chunks | `200` |
| `RAG_PIX2TEX_DEVICE` | `cpu` or `cuda` | `cpu` |
| `RAG_PIX2TEX_CHECKPOINT` | Path to Pix2Tex checkpoint | built-in |
| `RAG_VLLM_ENDPOINT` | Optional HTTP endpoint for LLM completions | unset |

---

## vLLM (Optional)

The repository assumes extraction-first RAG. If you want to add a generative final step:

1. Spin up a vLLM server (e.g. `vllm serve Qwen/Qwen2.5-7B-Instruct`).
2. Set `RAG_VLLM_ENDPOINT=http://localhost:8001/generate`.
3. The `/ask` endpoint will automatically forward the Markdown context to that endpoint, expecting a simple JSON payload:
   ```json
   {
     "prompt": "...",
     "max_tokens": 512,
     "temperature": 0.1
   }
   ```

If no vLLM endpoint is configured, `/ask` returns a deterministic answer constructed from retrieved citations.

---

## Project Layout

```
.
├── docker-compose.yml
├── requirements.txt
├── src/
│   ├── api.py               # FastAPI app exposing /ask
│   ├── config.py            # Settings + env handling
│   ├── ingest_pdf.py        # PDF → Weaviate ingestion pipeline
│   ├── rag_graph.py         # Hybrid retrieval + Markdown assembly
│   ├── utils.py             # Chunking and helper utilities
│   └── weaviate_client.py   # Client factory + schema management
└── data/                    # Drop PDFs and assets here (ignored)
```

---

## Adding Headings & Sections

By default the ingestor only relies on the PDF’s raw text stream. If a particular textbook contains reliable structural hints (e.g. TOC tags, consistent “Пример” headings, etc.), subclass `PDFIngestor` in `src/ingest_pdf.py` to override `extract_page_structure`. For heavily formatted material, consider integrating [`unstructured`](https://github.com/Unstructured-IO/unstructured) or [`docling`](https://github.com/DS4SD/docling).

---

## Extending the Pipeline

- **Cross-Encoder Re-Ranking**: Add an intermediate re-ranker in `rag_graph.py` before building the Markdown context.
- **Page Preview Endpoint**: Implement `/cite/{book_id}/{page}` in `src/api.py` to pull raw content or signed URLs from object storage.
- **Fine-Grained Citations**: Populate `Chunk.citation_span` with start/end offsets so the frontend can highlight the exact origin sentence.

---

## License

MIT — see `LICENSE` for details (supply your preferred license).


