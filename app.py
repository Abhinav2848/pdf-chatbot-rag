import streamlit as st

from src.pdf_loader import load_pdf
from src.text_chunker import create_chunks
from src.embedding_service import load_embedding_model
from src.vector_store import create_vector_store
from src.retriever import get_retriever
from src.rag_chain import build_rag_chain

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Chatbot using Gemini")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    with open(f"uploads/{uploaded_file.name}", "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("Process PDF"):

        with st.spinner("Processing PDF..."):

            text = load_pdf(f"uploads/{uploaded_file.name}")

            chunks = create_chunks(text)

            embedding_model = load_embedding_model()

            vector_store = create_vector_store(
                chunks,
                embedding_model
            )

            retriever = get_retriever(vector_store)

            rag_chain = build_rag_chain(retriever)

            st.session_state.rag_chain = rag_chain

        st.success("✅ PDF processed successfully!")

st.divider()

question = st.text_input("💬 Ask a Question")

if st.button("Ask"):

    if "rag_chain" not in st.session_state:

        st.warning("Please upload and process a PDF first.")

    elif question.strip() == "":

        st.warning("Please enter a question.")

    else:

        with st.spinner("Generating Answer..."):

            response = st.session_state.rag_chain.invoke(
                {
                    "input": question
                }
            )

        st.subheader("🤖 Answer")

        st.write(response["answer"])