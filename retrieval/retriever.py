from embeddings.embedding_math import text_to_embedding
from vector_store.in_memory_store import InMemoryVectorStore


class Retriever:
    def __init__(self, store: InMemoryVectorStore):
        self.store = store

    def retrieve(self, query: str, top_k: int = 2) -> list[str]:
        """
        Retrieve relevant text chunks for a query.
        1. Embed query → 2. Vector search → 3. Return top_k texts
        """
        # Embed the query using our toy embedding model
        query_vector = text_to_embedding(query)

        # Search vector store for most similar chunks
        return self.store.search(query_vector, top_k=top_k)


if __name__ == "__main__":
    store = InMemoryVectorStore()

    texts = [
        "LLMs hallucinate without grounding",
        "RAG reduces hallucinations by retrieval",
        "Vector similarity enables document search"
    ]

    from embeddings.embedder import embed_chunks
    vectors = embed_chunks(texts)

    for t, v in zip(texts, vectors):
        store.add(t, v)

    retriever = Retriever(store)

    query = "How does RAG reduce hallucinations?"
    results = retriever.retrieve(query, top_k=2)

    print("Query:", query)
    print("Retrieved:", results)
