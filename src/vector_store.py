from langchain_community.vectorstores import FAISS

from src.embeddings import get_embeddings


def create_vector_store(documents):

    embeddings = get_embeddings()

    vector_db = FAISS.from_documents(
        documents,
        embeddings
    )

    vector_db.save_local(
        "faiss_index"
    )

    return vector_db


def load_vector_store():

    embeddings = get_embeddings()

    vector_db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db