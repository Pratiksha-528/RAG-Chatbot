def get_retriever(store, k=4):
    return store.as_retriever(search_kwargs={"k": k})

def retrieve(retriever, query: str) -> list:
    results = retriever.invoke(query)
    print(f"[Retriever] Found {len(results)} relevant chunks")
    return results