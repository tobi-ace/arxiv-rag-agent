from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL

CLASSIFICATION_PROMPT = """Classify the following user question into exactly one category.

Categories:
- SPECIFIC: The user is asking about a specific technique, method, result, or concept. They want detailed information from paper contents. Examples: "What is LoRA?", "How does DPO work?", "What dropout rate did they use?"
- EXPLORATORY: The user wants an overview, a list of papers, or wants to know what's new in a topic area. They want breadth, not depth. Examples: "What are the latest papers on attention?", "What's new in neural net training?", "Show me papers about fine-tuning"
- FOLLOWUP: The user is referring to a previous answer or asking for clarification. Examples: "Tell me more about that", "Which papers discuss solutions to those?", "Can you elaborate?"

Respond with ONLY the category name (SPECIFIC, EXPLORATORY, or FOLLOWUP). Nothing else.

Question: {question}

Category:"""


def classify_query(question: str) -> str:
    """Classify a user query as SPECIFIC, EXPLORATORY, or FOLLOWUP."""
    prompt = ChatPromptTemplate.from_template(CLASSIFICATION_PROMPT)
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({"question": question}).strip().upper()

    if result not in ("SPECIFIC", "EXPLORATORY", "FOLLOWUP"):
        return "SPECIFIC"
    return result
