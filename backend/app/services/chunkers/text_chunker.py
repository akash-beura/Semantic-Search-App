def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")
    chunks = []
    step_size = chunk_size - overlap
    for start in range(0, len(text), step_size):
        chunk = text[start:start+chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks