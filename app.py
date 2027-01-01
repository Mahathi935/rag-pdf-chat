import groq
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from chunking import load_pdf_chunks
from vectorstore import create_collection, add_chunks
from llm import ask, get_client

load_dotenv()

st.set_page_config(page_title="AI PDF Chat", page_icon="📚", layout="wide")
st.title("📚 AI PDF Chat")
st.caption("Day 3: ask questions and get answers grounded in your PDFs, with citations")


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~80 MB)...")
def get_embedding_function():
    """Load the embedding model once and reuse it across reruns."""
    return DefaultEmbeddingFunction()


client = get_client()
if client is None:
    st.error(
        "No GROQ_API_KEY found. Create a `.env` file next to app.py containing "
        "`GROQ_API_KEY=your_key_here` (or add it as a secret when deployed), then restart."
    )
    st.stop()

# --- Sidebar settings ---
with st.sidebar:
    st.subheader("Chunking")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, step=100)
    overlap = st.slider("Overlap (characters)", 0, 400, 150, step=25)
    if overlap >= chunk_size // 2:
        st.warning("Overlap should be well below half the chunk size.")
    st.subheader("Retrieval")
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)
    min_score = st.slider(
        "Minimum similarity", 0.0, 0.6, 0.15, step=0.05,
        help="Chunks scoring below this are ignored. If the app says 'not found' too often, lower it.",
    )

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
    st.session_state.pop("last", None)  # old answer belongs to the old index

collection = st.session_state.collection
all_chunks = st.session_state.chunks

# --- Stats ---
lengths = [len(c["text"]) for c in all_chunks]
col1, col2, col3 = st.columns(3)
col1.metric("Files", len(uploaded_files))
col2.metric("Chunks indexed", len(all_chunks))
col3.metric("Avg chunk length", f"{sum(lengths) // len(lengths)} chars")

# --- Ask a question ---
st.subheader("💬 Ask your documents")
with st.form("ask_form"):
    question = st.text_input("Your question")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching your documents and writing an answer..."):
        try:
            result = ask(collection, client, question, k=top_k, min_score=min_score)
            result["question"] = question
            st.session_state.last = result
        except groq.AuthenticationError:
            st.error("Groq rejected your API key. Check GROQ_API_KEY.")
        except groq.NotFoundError:
            st.error("Groq says this model isn't available to your account. The model name in llm.py may need updating.")
        except groq.RateLimitError:
            st.error("Groq rate limit reached. Wait a minute and try again.")
        except groq.APIConnectionError:
            st.error("Couldn't reach Groq. Check your internet connection.")
        except groq.APIError as error:
            st.error(f"Groq returned an error: {error}")

last = st.session_state.get("last")
if last:
    st.markdown(f"**Q: {last['question']}**")
    if last["refused"]:
        st.warning(last["answer"])
    else:
        st.markdown(last["answer"])

    if last["cited"]:
        with st.expander(f"📎 Sources used ({len(last['cited'])})", expanded=True):
            for n in last["cited"]:
                hit = last["hits"][n - 1]
                st.markdown(f"**{hit['source']} — page {hit['page']}** (similarity {hit['score']:.2f})")
                st.caption(hit["text"])

    uncited = [h for i, h in enumerate(last["hits"], start=1) if i not in last["cited"]]
    if uncited:
        with st.expander(f"🔍 Retrieved but not cited ({len(uncited)})"):
            for hit in uncited:
                st.markdown(f"**{hit['source']} — page {hit['page']}** (similarity {hit['score']:.2f})")
                st.caption(hit["text"])

# --- Chunk inspector, kept for debugging ---
with st.expander("🧩 Chunk inspector"):
    df = pd.DataFrame(all_chunks)[["source", "page", "text"]]
    df["text"] = df["text"].str.slice(0, 120) + "..."
    st.dataframe(df, use_container_width=True, height=250)
