
from pathlib import Path

import chromadb

from app.services.embedding_service import generate_embeddings


# Store ChromaDB data inside the backend folder
BACKEND_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIR = BACKEND_DIR / "chroma_db"

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

# Create or reuse a collection
collection = client.get_or_create_collection(
    name="devops_runbooks",
    metadata={"hnsw:space": "cosine"}
)


def store_document_chunks(document_id: str, chunks: list):
    """
    Generate embeddings and store document chunks in ChromaDB.
    """

    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]

    # Generate vector embeddings
    embeddings = generate_embeddings(texts)

    ids = [
        f"{document_id}_{chunk['chunk_index']}"
        for chunk in chunks
    ]

    metadatas = [
        {
            "document_id": document_id,
            "chunk_index": chunk["chunk_index"],
            "start_char": chunk["start_char"],
            "end_char": chunk["end_char"]
        }
        for chunk in chunks
    ]

    # Save chunks and their embeddings
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def search_similar_chunks(query: str, top_k: int = 5):
    """
    Find document chunks relevant to the user's question.
    """

    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    return results


def delete_document_chunks(document_id: str):
    """
    Delete all vector records belonging to a document.
    """

    collection.delete(
        where={"document_id": document_id}
    )
