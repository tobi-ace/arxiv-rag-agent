from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL, LLM_TEMPERATURE, RETRIEVER_K
from src.router import classify_query
from src.vectorstore import hybrid_retrieve, metadata_filter_retrieve, rerank


PROMPT_TEMPLATE = """You are an AI research assistant. Your job is to answer
questions using ONLY the provided context from academic papers. If the context doesn't
contain enough information to answer, say "I don't have enough information in
the papers to answer that."

When answering, cite your sources at the end of your response under a "Sources:" section.
Format each source exactly like this (one per line pair, no extra punctuation):
Article: <paper title>
Link: <arxiv url>

Context:
{context}

Question: {question}

Answer:"""

SUMMARY_PROMPT = """You are an AI research assistant. The user is asking an exploratory
question about a topic area. Below are summaries (titles and abstracts) of relevant
papers. Give an overview of what these papers cover, highlighting key themes and findings.

When answering, cite each paper at the end under a "Sources:" section.
Format each source exactly like this (one per line pair, no extra punctuation):
Article: <paper title>
Link: <arxiv url>

Paper Summaries:
{context}

Question: {question}

Answer:"""


def format_docs(docs):
    """Join retrieved document contents with metadata for the prompt."""
    formatted = []
    for doc in docs:
        title = doc.metadata.get("title", "Unknown")
        url = doc.metadata.get("url", "")
        authors = doc.metadata.get("authors", "")
        published = doc.metadata.get("published", "")
        categories = doc.metadata.get("categories", "")
        page = doc.metadata.get("page")

        header = f"[Paper: {title}]({url})" if url else f"[Paper: {title}]"
        meta_parts = []
        if authors:
            meta_parts.append(f"Authors: {authors}")
        if published:
            meta_parts.append(f"Published: {published}")
        if categories:
            meta_parts.append(f"Categories: {categories}")
        if page is not None:
            meta_parts.append(f"Page: {page + 1}")
        if meta_parts:
            header += "\n" + " | ".join(meta_parts)
        formatted.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


class RAGPipeline:
    """Enhanced RAG pipeline with hybrid search, reranking, routing, and conversation history."""

    def __init__(self, vector_store, vector_retriever, bm25_retriever, summary_store=None):
        self.vector_store = vector_store
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.summary_store = summary_store
        self.llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
        self.chat_history: list = []

    def _retrieve_specific(self, question: str, filters=None):
        """Retrieve for specific factual questions using hybrid search + reranking."""
        if filters:
            docs = metadata_filter_retrieve(self.vector_store, question, filters)
        else:
            docs = hybrid_retrieve(question, self.vector_retriever, self.bm25_retriever)
        return rerank(question, docs)

    def _retrieve_exploratory(self, question: str):
        """Retrieve for exploratory questions using paper summaries."""
        if self.summary_store:
            retriever = self.summary_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": RETRIEVER_K},
            )
            return retriever.invoke(question)
        # Fallback to hybrid if no summary store
        return self._retrieve_specific(question)

    def _retrieval_query_for_followup(self, question: str) -> str:
        """Build a focused retrieval query from the current question + last assistant reply."""
        if not self.chat_history:
            return question
        # Take the last assistant message and strip it to a short excerpt so the
        # vector search stays on-topic rather than drowning in a long history blob.
        last_assistant = next(
            (m.content for m in reversed(self.chat_history) if isinstance(m, AIMessage)),
            "",
        )
        # Use only the first sentence of the assistant reply as context signal.
        first_sentence = last_assistant.split(".")[0][:200]
        return f"{first_sentence}. {question}"

    def query(self, question: str, filters=None) -> str:
        """Route the question, retrieve relevant docs, and generate an answer."""
        query_type = classify_query(question)

        if query_type == "FOLLOWUP":
            retrieval_query = self._retrieval_query_for_followup(question)
            docs = self._retrieve_specific(retrieval_query, filters)
            template = PROMPT_TEMPLATE
        elif query_type == "EXPLORATORY":
            docs = self._retrieve_exploratory(question)
            template = SUMMARY_PROMPT
        else:
            docs = self._retrieve_specific(question, filters)
            template = PROMPT_TEMPLATE

        context = format_docs(docs)
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()

        answer = chain.invoke({"context": context, "question": question})

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        return answer

    def stream(self, question: str, filters=None):
        """Stream the response token by token."""
        query_type = classify_query(question)

        if query_type == "FOLLOWUP":
            retrieval_query = self._retrieval_query_for_followup(question)
            docs = self._retrieve_specific(retrieval_query, filters)
            template = PROMPT_TEMPLATE
        elif query_type == "EXPLORATORY":
            docs = self._retrieve_exploratory(question)
            template = SUMMARY_PROMPT
        else:
            docs = self._retrieve_specific(question, filters)
            template = PROMPT_TEMPLATE

        context = format_docs(docs)
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()

        full_response = ""
        for chunk in chain.stream({"context": context, "question": question}):
            full_response += chunk
            yield chunk

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=full_response))

    def clear_history(self):
        """Clear conversation history."""
        self.chat_history.clear()
