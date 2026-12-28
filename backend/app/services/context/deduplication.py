"""
When we retrieve the DocumentCHunkRecords from the DB, we need to eliminate the duplicate records for efficient context buildign
"""
import numpy as np

def cosine_similarity(embedding_a: list[float], embedding_b: list[float]) -> float:
    vector_a = np.asarray(embedding_a, dtype=np.float32)
    vector_b = np.asarray(embedding_b, dtype=np.float32)

    if vector_a.shape != vector_b.shape:
        raise ValueError("Embedding dimensions must match")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0
    similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)
    return float(similarity)


def remove_semantic_duplicates(
        rows: list,
        similarity_threshold: float = 0.95
) -> list:
    result = []
    for candidate_chunk, candidate_document, candidate_distance in rows:
        is_duplicate = False

        for existing_chunk, _, _ in result:
            similarity = cosine_similarity(existing_chunk.embedding, candidate_chunk.embedding)
            if similarity >= similarity_threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            result.append(
                (candidate_chunk, candidate_document, candidate_distance)
            )
    return result