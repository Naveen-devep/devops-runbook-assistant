
from typing import List, Dict


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> List[Dict]:

    """
    Divide cleaned document text into smaller overlapping chunks.

    Args:
        text: Cleaned document text.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of shared characters between chunks.

    Returns:
        A list of dictionaries containing chunk information.
    """

    # Step 1: Validate input
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size")

    chunks = []

    # Step 2: Initialize starting position
    start = 0
    chunk_index = 0

    # Step 3: Generate chunks
    while start < len(text):

        end = start + chunk_size

        chunk_content = text[start:end]

        # Step 4: Store chunk information
        if chunk_content.strip():

            chunks.append({
                "chunk_index": chunk_index,
                "start_char": start,
                "end_char": end if end < len(text) else len(text),
                "text": chunk_content
            })

            chunk_index += 1

        # Step 5: Move forward with overlap
        start = end - chunk_overlap

    return chunks
