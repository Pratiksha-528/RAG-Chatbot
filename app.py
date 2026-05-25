import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embedder import get_embedder
from src.vector_store import build_vector_store, save_vector_store, load_vector_store
from src.retriever import get_retriever, retrieve
from src.generator import generate_answer

DOCS_PATH = "data/sample_docs"
INDEX_PATH = "faiss_index"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot")
st.caption("Ask questions about your documents!")

# ── load or build index ──────────────────────────────────────────
@st.cache_resource
def load_or_build():
    embedder = get_embedder()
    if os.path.exists(INDEX_PATH):
        store = load_vector_store(embedder, INDEX_PATH)
    else:
        docs = load_documents(DOCS_PATH)
        chunks = chunk_documents(docs)
        store = build_vector_store(chunks, embedder)
        save_vector_store(store, INDEX_PATH)
    return get_retriever(store, k=4)

with st.spinner("Loading index..."):
    retriever = load_or_build()

# ── chat history ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── user input ───────────────────────────────────────────────────
if query := st.chat_input("Ask something about your documents..."):

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            context_docs = retrieve(retriever, query)
            answer = generate_answer(query, context_docs)

            # ── source citations ─────────────────────────────────
            sources = list(set([
                os.path.basename(doc.metadata.get("source", "Unknown"))
                for doc in context_docs
            ]))

            st.markdown(answer)

            st.markdown("---")
            st.caption(f"📄 **Sources:** {', '.join(sources)}")

    st.session_state.messages.append({"role": "assistant", "content": answer})