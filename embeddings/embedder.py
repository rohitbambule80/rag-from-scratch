from embeddings.embedding_math import text_to_embedding


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """
    Convert text chunks into embedding vectors.
    Input: ["chunk1", "chunk2"]
    Output: [[0.1, 0.2, ...], [0.3, 0.1, ...]]
    """
    return [text_to_embedding(chunk.lower()) for chunk in chunks]


if __name__ == "__main__":
    chunks = [
        "retrieval augmented generation",
        "reduces hallucinations",
        "uses vector similarity"
    ]

    vectors = embed_chunks(chunks)
    for c, v in zip(chunks, vectors):
        print(f"'{c}' -> {v[:5]}... (dim={len(v)})")

    print("\nReady for vector DB storage!")
