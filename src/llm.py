from langchain_ollama import ChatOllama
import streamlit as st


@st.cache_resource
def get_llm(model_name):

    llm = ChatOllama(
        model=model_name,
        temperature=0.2
    )

    return llm