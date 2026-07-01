"""
rag_chain.py
Builds the retrieval-augmented generation chain: a Chroma retriever feeds the
top-k most relevant chunks into a prompt that instructs the LLM to answer
*only* from that context and cite which source it used. Uses LangChain's
Expression Language (LCEL) rather than the older, deprecated RetrievalQA chain.
"""

import os

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

load_dotenv()

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"  # fast, free-tier friendly; swap for a larger Groq model if needed
TOP_K = 4

PROMPT_TEMPLATE = """You are a financial research assistant. Answer the question using
ONLY the context below, which is excerpted from company filings. Every claim in your
answer must be traceable to the context.

Rules:
- If the context does not contain the answer, say "I don't have enough information in
  the provided documents to answer that."
- After your answer, list the sources you used in the format: [source: filename, page X]
- Do not use outside knowledge, even if you know the answer from general training.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs: list) -> str:
    """Format retrieved chunks with their source metadata so the LLM can cite them,
    and so we can show the user exactly what was retrieved."""
    formatted = []
    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")
        formatted.append(f"[source: {source}, page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def build_retriever(persist_dir: str = PERSIST_DIR, top_k: int = TOP_K):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vector_store.as_retriever(search_kwargs={"k": top_k})


def build_rag_chain(retriever=None):
    """Build the full LCEL chain: question -> retrieve -> stuff into prompt -> Groq -> answer."""
    if retriever is None:
        retriever = build_retriever()

    if not os.environ.get("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY not set. Copy .env.example to .env and add your key "
            "(get one free at https://console.groq.com)."
        )

    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(question: str):
    """Convenience function: ask a question, return (answer, retrieved_docs)."""
    chain, retriever = build_rag_chain()
    retrieved_docs = retriever.invoke(question)
    answer = chain.invoke(question)
    return answer, retrieved_docs
