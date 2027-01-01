import streamlit as st
import pandas as pd
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from chunking import load_pdf_chunks
from vectorstore import create_collection, add_chunks, search

st.set_page_config(page_title="AI PDF Chat", page_icon="📚", layout="wide")
st.title("📚 AI PDF Chat")
st.caption("Day 2: embed your PDFs and search them by meaning")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~80 MB)...")
def get_embedding_function():
    """Load the embedding model once and reuse it across reruns."""
    return DefaultEmbeddingFunction()


# --- Sidebar settings ---
with st.sidebar:
    st.subheader("Chunking")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, step=100)
    overlap = st.slider("Overlap (characters)", 0, 400, 150, step=25)
    if overlap >= chunk_size // 2:
        st.warning("Overlap should be well below half the chunk size.")
    st.subheader("Retrieval")
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)

uploaded_files = st.file_uploader(
    "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
)

if not uploaded_files:
    st.info("Upload at least one PDF to get started.")
    st.stop()

# --- Build the index only when the files or chunk settings change ---
index_key = (tuple((f.name, f.size) for f in uploaded_files), chunk_size, overlap)

if st.session_state.get("index_key") != index_key:
    all_chunks = []
    for uploaded in uploaded_files:
        uploaded.seek(0)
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

    collection = create_collection(get_embedding_function())
    progress = st.progress(0.0, text="Embedding chunks...")
    add_chunks(collection, all_chunks, on_progress=lambda p: progress.progress(p, text="Embedding chunks..."))
    progress.empty()

    st.session_state.index_key = index_key
    st.session_state.collection = collection
    st.session_state.chunks = all_chunks

collection = st.session_state.collection
all_chunks = st.session_state.chunks

# --- Stats ---
lengths = [len(c["text"]) for c in all_chunks]
col1, col2, col3 = st.columns(3)
col1.metric("Files", len(uploaded_files))
col2.metric("Chunks indexed", len(all_chunks))
col3.metric("Avg chunk length", f"{sum(lengths) // len(lengths)} chars")

# --- Semantic search ---
st.subheader("🔎 Search your documents")
query = st.text_input("Ask something about your documents")

if query:
    hits = search(collection, query, k=top_k)
    st.caption("Similarity is cosine similarity: closer to 1.0 means closer in meaning.")
    for rank, hit in enumerate(hits, start=1):
        label = f"#{rank} · {hit['source']} · page {hit['page']} · similarity {hit['score']:.2f}"
        with st.expander(label, expanded=(rank == 1)):
            st.write(hit["text"])

# --- Day 1 chunk inspector, kept for debugging ---
with st.expander("🧩 Chunk inspector"):
    df = pd.DataFrame(all_chunks)[["source", "page", "text"]]
    df["text"] = df["text"].str.slice(0, 120) + "..."
    st.dataframe(df, use_container_width=True, height=250)
