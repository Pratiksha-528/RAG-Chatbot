

from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(docs: list, chunk_size=500, chunk_overlap=50) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    print(f"[Chunker] Created {len(chunks)} chunks")
    return chunks