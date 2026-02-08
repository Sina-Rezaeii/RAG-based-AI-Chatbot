# Document-Grounded RAG Chatbot (Flask + ChromaDB)

A small Flask app that answers questions using an English text corpus (RAG).  
It indexes `.txt` files from `data/`, stores embeddings in ChromaDB, and retrieves the most relevant chunks at query time.

## Features
- Document-grounded answers (retrieval + generation)
- Chunking: ~300–500 tokens with 50-token overlap
- Embeddings: `text-embedding-3-large`
- Top-k retrieval (default 5; configurable) + optional source file filtering
- Simple web UI + JSON API

## Project structure
- `data/` — input documents (`.txt`)
- `index_corpus.py` — builds/updates the vector index
- `app.py` — Flask server (UI + API)
- `retriever.py`, `embedding.py`, `chunking.py`, `config.py` — core logic
- `static/` — frontend assets

## Setup
1) Install dependencies:
- pip install -r requirements.txt

2) create .env and set: OPENAI_API_KEY=...
- python index_corpus.py
- python app.py