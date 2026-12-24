# PDF Q&A Application (RAG: LangChain + FAISS + Llama + Streamlit)

An end-to-end Retrieval-Augmented Generation (RAG) web application that allows users to upload PDF documents, index them into a vector database, and ask natural-language questions about their contents.

## Repository Structure
- `app.py` — Full Streamlit web app (PDF upload, chunking, HuggingFace embeddings, FAISS vector store, Ollama/Llama Q&A)
- `offline_demo.py` — Standalone verification script that extracts text, chunks, embeds (TF-IDF), and retrieves answers with zero external API keys
- `sample_docs/ai_handbook.pdf` — Sample 2-page PDF used for testing
- `sample_execution_log.json` — Executed retrieval output from `sample_docs/ai_handbook.pdf`
- `requirements.txt` — Python dependencies

## Setup & Running the App
```bash
pip install -r requirements.txt
ollama pull llama3.2          # Optional: for local Llama LLM generation
streamlit run app.py
```

## Quick Offline Test (No Ollama Needed)
```bash
python offline_demo.py
```
