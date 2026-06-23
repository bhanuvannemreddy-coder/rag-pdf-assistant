import os
import shutil
import time
import streamlit as st

from src.pdf_loader import extract_pdf_pages
from src.chunking import create_chunks

from src.vector_store import (
    create_vector_store,
    load_vector_store
)

from src.retriever import get_retriever

from src.qa_chain import (
    build_qa_chain,
    ask_question
)

from src.memory import initialize_memory

from src.utils import extract_sources


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG PDF Assistant")
st.caption(
    "Ask questions from multiple PDFs using LangChain, FAISS, Ollama, and RAG"
)

# ==========================================
# SESSION MEMORY
# ==========================================

initialize_memory()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙ Settings")

    model_name = st.selectbox(
        "Choose Model",
        [
            "llama3.2:1b",
            "llama3.2:3b",
            "mistral",
            "phi3"
        ]
    )

    pdf_docs = st.file_uploader(
        "Upload PDF Files",
        accept_multiple_files=True,
        type=["pdf"]
    )

    if pdf_docs:

        st.write("### Uploaded PDFs")

        for pdf in pdf_docs:

            st.write(f"📄 {pdf.name}")

    if st.button("Process PDFs"):

        if not pdf_docs:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            with st.spinner(
                "Processing PDFs..."
            ):

                start = time.time()

                pages = extract_pdf_pages(
                    pdf_docs
                )

                documents = create_chunks(
                    pages
                )

                if os.path.exists(
                    "faiss_index"
                ):

                    shutil.rmtree(
                        "faiss_index"
                    )

                create_vector_store(
                    documents
                )

                elapsed = (
                    time.time() - start
                )

                st.success(
                    "PDF Processing Complete!"
                )

                st.info(
                    f"Processed in {elapsed:.2f} sec"
                )

    st.divider()

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()

# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

# ==========================================
# USER INPUT
# ==========================================

prompt = st.chat_input(
    "Ask a question from your PDFs..."
)

# ==========================================
# QUESTION ANSWERING
# ==========================================

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    if not os.path.exists(
        "faiss_index"
    ):

        st.error(
            "Please upload and process PDFs first."
        )

        st.stop()

    try:

        vector_db = load_vector_store()

        retriever = get_retriever(
            vector_db
        )

        chain = build_qa_chain(
            retriever,
            model_name
        )

        start_time = time.time()
        response = ask_question(
            chain,
            prompt
        )

        response_time = (
            time.time() - start_time
        )

        answer = response.get(
    "result",
    "No answer generated."
)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        with st.chat_message(
            "assistant"
        ):

            st.markdown(answer)

        # ==========================
        # SOURCES
        # ==========================

        citations = extract_sources(
            response["source_documents"]
        )

        if citations:

            st.subheader(
                "📚 Sources"
            )

            for item in citations:

                st.write(
                    f"📄 {item['source']} | Page {item['page']}"
                )

        # ==========================
        # METRICS
        # ==========================

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Retrieved Chunks",
                len(
                    response[
                        "source_documents"
                    ]
                )
            )

        with col2:

            st.metric(
                "Response Time",
                f"{response_time:.2f}s"
            )

        # ==========================
        # RETRIEVED CHUNKS
        # ==========================

        with st.expander(
            "Retrieved Context"
        ):

            for idx, doc in enumerate(
                response[
                    "source_documents"
                ],
                start=1
            ):

                st.markdown(
                    f"### Chunk {idx}"
                )

                st.write(
                    doc.page_content
                )

                st.write(
                    f"Source: {doc.metadata['source']}"
                )

                st.write(
                    f"Page: {doc.metadata['page']}"
                )

                st.divider()

    except Exception as e:

        import traceback

        st.error(str(e))

        st.code(
    traceback.format_exc()
)