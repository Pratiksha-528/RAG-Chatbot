from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

def generate_answer(query: str, context_docs: list) -> str:
    context = "\n\n".join([doc.page_content for doc in context_docs])

    llm = ChatOllama(
        model="llama3.2",
        temperature=0,
    )

    messages = [
        SystemMessage(content=(
            "You are a helpful assistant. Answer the user's question "
            "using ONLY the context provided below. If the answer is not "
            "in the context, say 'I dont know based on the provided documents.'\n\n"
            f"CONTEXT:\n{context}"
        )),
        HumanMessage(content=query)
    ]

    response = llm.invoke(messages)
    return response.content