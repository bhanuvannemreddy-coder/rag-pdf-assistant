from langchain.prompts import PromptTemplate


def get_prompt():

  template = """
You are an intelligent PDF assistant.

Use ONLY the provided context.

If answer is not present in context say:

"Answer is not available in the provided context."

Context:
{context}

Question:
{question}

Answer:
"""

  return PromptTemplate(
        template=template,
        input_variables=[
    "context",
    "question"
]
    )

from langchain.chains import RetrievalQA

from src.llm import get_llm


def build_qa_chain(
    retriever,
    model_name
):

    prompt = get_prompt()

    qa_chain = RetrievalQA.from_chain_type(
    llm=get_llm(model_name),
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={
        "prompt": prompt
    }
)

    return qa_chain

def ask_question(
    chain,
    query
):

    response = chain.invoke(
    {
        "query": query,

    }
)

    return response