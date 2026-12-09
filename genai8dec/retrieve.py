"""Rank text chunks by cosine similarity to a query embedding."""

import math

from split import Chunk


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Calculate cosine similarity for two vectors of equal dimensions."""
    if len(left) != len(right):
        raise ValueError("embedding vectors must have matching dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve(
    query_embedding: list[float],
    chunks: list[Chunk],
    chunk_embeddings: list[list[float]],
    top_k: int = 4,
) -> list[Chunk]:
    """Return the chunks with the highest cosine similarity to the query."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if len(chunks) != len(chunk_embeddings):
        raise ValueError("each chunk must have exactly one embedding")
    if not chunks:
        return []

    ranked = [
        (cosine_similarity(query_embedding, embedding), index)
        for index, embedding in enumerate(chunk_embeddings)
    ]
    ranked.sort(key=lambda result: result[0], reverse=True)
    return [chunks[index] for _, index in ranked[:top_k]]
