from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

query = (
    "How does Spring Boot handle transaction "
    "rollback on runtime exceptions?"
)

chunks = [
    "Spring Boot supports automatic database configuration.",

    "ControllerAdvice handles exceptions across controllers.",

    "By default, Spring rolls back transactions "
    "when a RuntimeException is thrown.",

    "The Transactional annotation defines "
    "transaction boundaries in Spring.",

    "HikariCP provides database connection pooling."
]

pairs = [
    (query, chunk)
    for chunk in chunks
]

scores = model.predict(pairs)

ranked_results = sorted(
    zip(chunks, scores),
    key = lambda result: result[1],
    reverse=True
)

for rank, (chunk, score) in enumerate(
    ranked_results, start=1
):
    print(f"Rank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Content: {chunk}")
    print("-" * 50)