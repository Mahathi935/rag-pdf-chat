# 📚 AI PDF Chat

Chat with your PDF documents. Upload one or more PDFs, ask questions, and get answers grounded in the documents, with page-level source citations.

Built as a retrieval-augmented generation (RAG) pipeline: PDFs are split into overlapping chunks, embedded into a vector database, and the most relevant chunks are retrieved to answer each question.

## Live demo
👉 (add your Streamlit Cloud link here once deployed)

## Tech stack
Python · Streamlit · pypdf · ChromaDB · Groq API

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
