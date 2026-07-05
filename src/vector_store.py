from langchain_chroma import Chroma


def create_vector_store(chunks, embedding_model):
    """
    Create and store embeddings in ChromaDB
    """

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    return vector_store