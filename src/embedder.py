from langchain_community.embeddings import HuggingFaceEmbeddings



def get_embedder():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",   # downloads once (~90MB), offline after
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )