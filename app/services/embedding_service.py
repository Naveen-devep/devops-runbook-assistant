
from typing import List
from sentence_transformers import SentenceTransformer

# Embedding model name
MODEL_NAME = "all-MiniLM-L6-v2"

# Load the model once and reuse it
_model = None


def get_embedding_model():
    """
    Load the embedding model only once.
    """
    global _model

    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded successfully")

    return _model


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Convert a list of text chunks into numerical embeddings.
    """

    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()


def generate_single_embedding(text: str) -> List[float]:
    """
    Generate an embedding for a single text.
    """

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True
    )

    return embedding.tolist()
