# 🚀 ISRO / NASA Mission Brief — RAG Pipeline
### SISTec Gandhi Nagar | Build with RAG | Problem Statement #10

---

## Architecture

```
Documents (built-in + PDF + TXT + Web)
         │
         ▼
  DocumentLoader          ← PyPDF / requests / BeautifulSoup
         │
         ▼
  RecursiveTextSplitter   ← chunk_size=600, overlap=120
         │
         ▼
  HuggingFace Embeddings  ← sentence-transformers/all-MiniLM-L6-v2
         │
         ▼
  FAISS Vector Store      ← local, persisted to disk
         │
         ▼
  Similarity Retrieval    ← top-k=4 chunks
         │
         ▼
  LLM (Claude / GPT-4)    ← custom mission-expert prompt
         │
         ▼
  Answer + Cited Chunks   → terminal or Streamlit UI
```

---

## Quick Start

```bash
# 1. Clone / download files
# 2. Install dependencies
pip install -r requirements.txt

# 3. Set API key (Anthropic)
export ANTHROPIC_API_KEY="sk-ant-..."

# 4. Run CLI demo
python rag_pipeline.py

# 5. OR run Streamlit web UI
streamlit run streamlit_app.py
```

---

## Files

| File | Purpose |
|------|---------|
| `rag_pipeline.py` | Full RAG pipeline (load → split → embed → retrieve → generate) |
| `streamlit_app.py` | Web UI with Q&A / Timeline / Compare tabs |
| `requirements.txt` | All Python dependencies |
| `mission_docs/` | Drop extra PDFs or TXTs here |

---

## Built-in Mission Knowledge Base

| Mission | Agency | Status |
|---------|--------|--------|
| Chandrayaan-3 | ISRO | ✅ Landed Aug 2023 |
| Mangalyaan (MOM) | ISRO | ✅ Mars orbit 2014 |
| Aditya-L1 | ISRO | ✅ L1 orbit Jan 2024 |
| Artemis Program | NASA | 🔄 Ongoing |
| James Webb ST | NASA | ✅ L2 orbit Jul 2022 |
| Perseverance | NASA | ✅ Mars surface 2021 |

---

## Features

- **Multi-source loading**: built-in corpus, PDFs, TXT files, web scraping
- **Semantic search**: FAISS + sentence-transformers (no paid API for embeddings)
- **Cited answers**: every answer shows which chunks it came from + relevance score
- **Timeline extraction**: pulls date events for any mission
- **Mission comparison**: side-by-side analysis of two missions
- **Streamlit UI**: interactive web app with 3 tabs
- **Persistent index**: FAISS index saved to disk (fast reload)

---

## Evaluation Criteria Mapping

| Criterion | Implementation |
|-----------|---------------|
| Scientific accuracy | RAG grounds answers in mission documents, not hallucination |
| Source citation | Every answer shows chunk ID, title, agency, relevance score |
| Explanation quality | Custom prompt enforces structured: answer → details → timeline → significance |
| Presentation | Rich terminal output + Streamlit web UI |

---

## Adding More Documents

1. Drop PDFs in `mission_docs/` folder
2. Run again — they auto-load and re-index
3. Or add URLs to `load_all(urls=[...])` for web scraping

---

*Problem #10 | Science Explainer | Two Day Workshop cum Competition | SISTec Gandhi Nagar*
