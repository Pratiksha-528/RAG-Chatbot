from langchain_community.vectorstores import FAISS

def build_vector_store(chunks: list, embedder) -> FAISS:
    store = FAISS.from_documents(chunks, embedder)
    print(f"[VectorStore] Built FAISS index with {len(chunks)} chunks")
    return store

def save_vector_store(store: FAISS, path="faiss_index"):
    store.save_local(path)
    print(f"[VectorStore] Saved to {path}/")

def load_vector_store(embedder, path="faiss_index") -> FAISS:
    store = FAISS.load_local(
        path, embedder,
        allow_dangerous_deserialization=True
    )
    print(f"[VectorStore] Loaded from {path}/")
    return store