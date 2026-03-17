from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL, LLM_TEMPERATURE, RETRIEVER_K


PROMPT_TEMPLATE = """You are an AI research assistant. Your job is to answer
questions using ONLY the provided context from academic papers. If the context doesn't
contain enough information to answer, say "I don't have enough information in
the papers to answer that."

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs):
    """Join retrieved document contents into a single string for the prompt."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vector_store):
    """Build the LCEL RAG chain: retriever -> prompt -> LLM -> output parser."""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K},
    )

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def query(chain, question: str) -> str:
    """Run a question through the RAG chain and return the answer."""
    return chain.invoke(question)
