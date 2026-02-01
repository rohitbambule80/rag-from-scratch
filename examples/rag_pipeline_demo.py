from chunking.simple_chunker import chunk_text
from embeddings.embedder import embed_chunks
from vector_store.in_memory_store import InMemoryVectorStore
from retrieval.retriever import Retriever


def build_rag_context(docs: list[str], query: str, chunk_size: int = 10, top_k: int = 2) -> list[str]:
    """
    End-to-end RAG pipeline:
    documents → chunks → embeddings → retrieval
    Returns prompt-ready context chunks.
    """
    # Step 1: Chunk all documents
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc, chunk_size)
        all_chunks.extend(chunks)

    # Step 2: Embed chunks
    vectors = embed_chunks(all_chunks)

    # Step 3: Store in vector database
    store = InMemoryVectorStore()
    for chunk, vector in zip(all_chunks, vectors):
        store.add(chunk, vector)

    # Step 4: Create retriever and search
    retriever = Retriever(store)
    relevant_chunks = retriever.retrieve(query, top_k=top_k)

    return relevant_chunks


if __name__ == "__main__":
    documents = [
        "Large Language Models hallucinate when they lack grounding.",
        "Retrieval Augmented Generation reduces hallucinations by injecting relevant documents.",
        "Vector databases enable fast similarity search over embeddings."
    ]

    query = "How does RAG reduce hallucinations?"

    context_chunks = build_rag_context(documents, query)

    print("Query:", query)
    print("\nRetrieved context:")
    for i, c in enumerate(context_chunks, 1):
        print(f"{i}. {c}")
