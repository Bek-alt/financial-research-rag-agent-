"""
ingest.py
Load 10-K / earnings report PDFs from data/raw_pdfs/, split them into chunks,
embed each chunk with a sentence-transformer, and persist them in a local
Chroma vector store.

This is the "build the index" step — run it once whenever you add/change documents.
"""

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

RAW_PDF_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw_pdfs")
PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def load_documents(raw_pdf_dir: str = RAW_PDF_DIR) -> list:
    """Load every PDF in raw_pdf_dir. Each page becomes one LangChain Document,
    already tagged with metadata (source filename + page number) for citations."""
    documents = []
    pdf_files = [f for f in os.listdir(raw_pdf_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {raw_pdf_dir}. Drop a few 10-K / earnings report "
            f"PDFs there before running ingest.py."
        )

    for filename in pdf_files:
        path = os.path.join(raw_pdf_dir, filename)
        print(f"Loading {filename}...")
        loader = PyPDFLoader(path)
        documents.extend(loader.load())

    print(f"Loaded {len(documents)} pages from {len(pdf_files)} PDF(s).")
    return documents


def chunk_documents(documents: list) -> list:
    """Split loaded documents into overlapping chunks suitable for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def build_vector_store(chunks: list, persist_dir: str = PERSIST_DIR) -> Chroma:
    """Embed chunks and persist them to a local Chroma vector store."""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Embedding chunks and writing to Chroma (this can take a minute)...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    print(f"Vector store persisted to {persist_dir}")
    return vector_store


def main():
    documents = load_documents()
    chunks = chunk_documents(documents)
    build_vector_store(chunks)
    print("\nIngestion complete. You can now run query.py to ask questions.")


if __name__ == "__main__":
    main()
