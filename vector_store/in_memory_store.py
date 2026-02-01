from embeddings.cosine_similarity import cosine_similarity


class InMemoryVectorStore:
    def __init__(self):
        self.vectors = []  # list of (text, vector)

    def add(self, text: str, vector: list[float]):
        """
        Add a text chunk and its embedding to the store.
        """
        self.vectors.append((text, vector))

    def search(self, query_vector: list[float], top_k: int = 2) -> list[str]:
        """
        Return top_k most similar text chunks.
        """
        if not self.vectors:
            return []

        # Calculate similarity scores for all stored vectors
        scores = []
        for text, stored_vector in self.vectors:
            score = cosine_similarity(query_vector, stored_vector)
            scores.append((text, score))

        # Sort by similarity descending, return top_k texts
        scores.sort(key=lambda x: x[1], reverse=True)
        return [text for text, _ in scores[:top_k]]


if __name__ == "__main__":
    store = InMemoryVectorStore()

    texts = [
        "LLMs generate text",
        "RAG reduces hallucinations",
        "Vector databases enable similarity search"
    ]

    from embeddings.embedder import embed_chunks
    vectors = embed_chunks(texts)

    for t, v in zip(texts, vectors):
        store.add(t, v)

    query = "How does RAG help?"
    from embeddings.embedding_math import text_to_embedding
    q_vec = text_to_embedding(query)

    results = store.search(q_vec, top_k=2)
    print("Query:", query)
    print("Top results:", results)
