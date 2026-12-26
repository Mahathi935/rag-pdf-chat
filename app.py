import streamlit as st
import pandas as pd
from chunking import load_pdf_chunks

st.set_page_config(page_title="AI PDF Chat", page_icon="📚", layout="wide")
st.title("📚 AI PDF Chat")
st.caption("Day 1: upload PDFs and split them into searchable chunks")

# --- Sidebar: chunking settings ---
with st.sidebar:
    st.subheader("Chunking settings")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, step=100)
    overlap = st.slider("Overlap (characters)", 0, 400, 150, step=25)
    if overlap >= chunk_size // 2:
        st.warning("Overlap should be well below half the chunk size.")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
)

if not uploaded_files:
    st.info("Upload at least one PDF to get started.")
    st.stop()

all_chunks = []
for uploaded in uploaded_files:
    with st.spinner(f"Reading {uploaded.name}..."):
        chunks, total_pages, empty_pages = load_pdf_chunks(
            uploaded, uploaded.name, chunk_size, overlap
        )
    all_chunks.extend(chunks)

    if empty_pages:
        st.warning(
            f"{uploaded.name}: {empty_pages} of {total_pages} pages had no "
            "extractable text (likely scanned images) and were skipped."
        )

if not all_chunks:
    st.error("No text could be extracted from the uploaded files.")
    st.stop()

# --- Stats ---
lengths = [len(c["text"]) for c in all_chunks]
col1, col2, col3 = st.columns(3)
col1.metric("Files", len(uploaded_files))
col2.metric("Chunks", len(all_chunks))
col3.metric("Avg chunk length", f"{sum(lengths) // len(lengths)} chars")

# --- Preview table ---
st.subheader("Chunk overview")
df = pd.DataFrame(all_chunks)[["source", "page", "text"]]
df["text"] = df["text"].str.slice(0, 120) + "..."
st.dataframe(df, use_container_width=True, height=250)

# --- Inspect one chunk in full ---
st.subheader("Inspect a chunk")
index = st.number_input("Chunk number", 1, len(all_chunks), 1)
chosen = all_chunks[index - 1]
st.caption(f"{chosen['source']} — page {chosen['page']} — id: {chosen['id']}")
st.text_area("Chunk text", chosen["text"], height=200)
