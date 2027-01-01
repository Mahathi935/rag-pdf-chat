import uuid
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

BATCH_SIZE = 64  # how many chunks to embed and store at a time


def create_collection(embedding_function=None):
    """Create a fresh, empty, in-memory Chroma collection.

    The embedding function turns text into vectors (lists of numbers).
    Chroma's default is a small local model (all-MiniLM-L6-v2): free, no API key.
    """
    client = chromadb.EphemeralClient()
    return client.create_collection(
        name=f"pdf_{uuid.uuid4().hex[:12]}",  # unique name per session
        embedding_function=embedding_function or DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},  # compare vectors by cosine similarity
    )


def add_chunks(collection, chunks, on_progress=None):
    """Embed chunks and store them, a batch at a time."""
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
        if on_progress:
            on_progress(min(start + BATCH_SIZE, len(chunks)) / len(chunks))


def search(collection, query, k=5):
    """Return the k chunks most similar in meaning to the query."""
    total = collection.count()
    if total == 0 or not query.strip():
        return []

    result = collection.query(query_texts=[query], n_results=min(k, total))

    hits = []
    for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            {
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "score": 1 - distance,  # cosine distance -> similarity
            }
        )
    return hits
