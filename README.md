# Financial Research RAG Agent

A retrieval-augmented generation (RAG) system for answering questions about company
filings (10-Ks, earnings reports) with grounded, cited answers — built to avoid the
hallucination problem of asking an LLM about specific financial documents directly.

## How it works

```
PDF filings  →  chunked  →  embedded  →  stored in Chroma (vector DB)
                                              │
question  ───────────────────────────────────┤
                                              ▼
                              top-k most relevant chunks retrieved
                                              │
                                              ▼
                    chunks + question stuffed into a grounding prompt
                                              │
                                              ▼
                         Groq (Llama 3.1) generates an answer,
                         citing which chunk/page it used
```

Concretely:

1. **Ingestion** (`src/ingest.py`): PDFs in `data/raw_pdfs/` are loaded page-by-page,
   split into ~1000-character overlapping chunks, embedded with
   [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
   (the same embedding model used in my [FinBench risk prediction project](https://github.com/Bek-alt/finbench-risk-prediction)),
   and persisted to a local [Chroma](https://www.trychroma.com/) vector store.
2. **Retrieval + generation** (`src/rag_chain.py`): for a given question, Chroma returns
   the top-4 most semantically similar chunks. These are inserted into a prompt that
   instructs the LLM to answer *only* from that context, cite its sources, and explicitly
   say so if the answer isn't in the retrieved chunks — rather than falling back on its
   own general knowledge (which would defeat the purpose of grounding the answer in the
   actual filing). Generation uses [Groq](https://groq.com/)'s fast Llama 3.1 inference.
3. **Querying** (`src/query.py`): a CLI to ask questions interactively and see both the
   retrieved chunks and the final answer, so you can sanity-check that the retrieval step
   actually found relevant material before trusting the generated answer.

Built with [LangChain](https://www.langchain.com/) (LCEL — the current, non-deprecated
chain-composition API) for the retriever/prompt/LLM orchestration.

## Setup

```bash
git clone https://github.com/Bek-alt/financial-research-rag-agent.git
cd financial-research-rag-agent
pip install -r requirements.txt
```

Get a free Groq API key at [console.groq.com](https://console.groq.com), then:

```bash
cp .env.example .env
# edit .env and paste in your key
```

Add a few PDFs to `data/raw_pdfs/` — 10-Ks or earnings reports work well. (SEC filings
for any public company can be downloaded free from
[SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany).)

## Usage

Build the index (run once, or whenever you add/change PDFs):

```bash
cd src
python ingest.py
```

Ask questions:

```bash
python query.py "What were the main risk factors disclosed in the filing?"
```

Or run it interactively:

```bash
python query.py
```

Or use the notebook (`notebooks/demo.ipynb`) for a walkthrough with retrieved-chunk
inspection.

## Design choices worth knowing for discussion

**Why a grounding prompt with an explicit "say so if you don't know" instruction?**
Without it, LLMs will often answer from general pretraining knowledge when retrieval
comes up empty or irrelevant — which silently defeats the point of RAG. Forcing an
explicit fallback makes failures visible instead of confidently wrong.

**Why citations in the prompt rather than just trusting retrieval order?**
Citations let you verify that an answer is actually traceable to a specific page in a
specific document, not just plausible-sounding. This is also what makes failures
debuggable: if the answer is wrong, you can check whether retrieval found the wrong
chunks, or generation misread the right ones.

**Why Chroma instead of building cosine similarity by hand?**
At small scale (a handful of documents), brute-force cosine similarity over a NumPy
array would work identically and is worth understanding as the underlying mechanism —
that's literally what a vector database does. Chroma is used here because it's the
standard tool for this in production-style RAG systems, and because it persists the
index to disk, so re-running queries doesn't require re-embedding every chunk each time.

**Why LangChain's LCEL instead of plain function calls?**
LCEL chains are declarative and composable (`retriever | format_docs` pipes naturally
into the rest of the chain), and it's the current idiomatic way to build LangChain
pipelines — the older `RetrievalQA` chain is deprecated. Understanding LCEL is also
directly transferable to building more complex chains (multi-step retrieval, agents,
tool use) later.

## Limitations & possible extensions

- No re-ranking step — retrieval relies purely on embedding similarity, which can miss
  keyword-exact matches (e.g. specific dollar figures). A hybrid (BM25 + embedding)
  retriever would likely improve precision.
- No chunk-level evaluation of retrieval quality (e.g. recall@k against a labeled set of
  question/answer pairs) — would be a good next step to quantify retrieval performance
  rather than only checking outputs by eye.
- Single-turn Q&A only — no conversational memory across questions.
- PDF parsing is naive (page-level text extraction); tables and figures in filings often
  don't extract cleanly, which is a common real-world RAG limitation worth being upfront
  about rather than hiding.

## Tech stack

Python, LangChain (LCEL), Chroma, sentence-transformers, Groq (Llama 3.1), pypdf.
