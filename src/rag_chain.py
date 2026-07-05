from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

from src.llm_service import load_llm
from src.prompt_template import RAG_PROMPT


def build_rag_chain(retriever):
    llm = load_llm()

    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=RAG_PROMPT
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    return retrieval_chain