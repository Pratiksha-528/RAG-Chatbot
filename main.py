from dotenv import load_dotenv
load_dotenv()

import os
from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embedder import get_embedder
from src.vector_store import build_vector_store, save_vector_store, load_vector_store
from src.retriever import get_retriever, retrieve
from src.generator import generate_answer

DOCS_PATH = "data/sample_docs"
INDEX_PATH = "faiss_index"

def build_index():
    docs = load_documents(DOCS_PATH)
    chunks = chunk_documents(docs)
    embedder = get_embedder()
    store = build_vector_store(chunks, embedder)
    save_vector_store(store, INDEX_PATH)
    return store, embedder

def load_index():
    embedder = get_embedder()
    store = load_vector_store(embedder, INDEX_PATH)
    return store, embedder

def main():
    if not os.path.exists(INDEX_PATH):
        print("⚙️  Building index for the first time...")
        store, embedder = build_index()
    else:
        print("✅ Loading existing index...")
        store, embedder = load_index()

    retriever = get_retriever(store, k=4)

    print("\n🤖 RAG System Ready! Type 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        context_docs = retrieve(retriever, query)
        answer = generate_answer(query, context_docs)
        print(f"\nAssistant: {answer}\n")

if __name__ == "__main__":
    main()