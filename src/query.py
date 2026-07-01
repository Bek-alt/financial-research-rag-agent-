"""
query.py
Simple CLI: ask questions about the ingested filings and get grounded,
cited answers back.

Usage:
    python query.py "What were the company's main revenue drivers last quarter?"
    python query.py            # interactive mode, asks repeatedly until you type 'exit'
"""

import sys

from rag_chain import ask


def print_answer(question: str):
    print(f"\nQ: {question}")
    answer, retrieved_docs = ask(question)

    print("\n--- Retrieved chunks ---")
    for i, doc in enumerate(retrieved_docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"  [{i}] {source} (page {page}): {preview}...")

    print(f"\nA: {answer}\n")


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print_answer(question)
        return

    print("Financial Research RAG Agent — type a question, or 'exit' to quit.\n")
    while True:
        question = input("Q: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print_answer(question)


if __name__ == "__main__":
    main()
