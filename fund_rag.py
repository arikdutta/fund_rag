"""
Fund Management RAG System
---------------------------
A mini Retrieval-Augmented Generation (RAG) demo built for a fund management
context (e.g., Fidelity). It ingests fund fact sheets / research notes into a
vector database and answers analyst questions grounded in the retrieved text.

Design highlights relevant to asset-management use cases:
- Chunking with metadata (fund ticker, doc type, as-of date) for filtering.
- Local embeddings + FAISS vector store (no external API required to run).
- Optional LLM synthesis via Anthropic if an API key is present; otherwise
  falls back to an extractive answer so the demo always runs.
- Metadata filtering (e.g., restrict retrieval to a single fund).

Run:
    pip install -r requirements.txt
    python fund_rag.py                # runs the demo Q&A
    python fund_rag.py --interactive  # ask your own questions
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

import numpy as np

try:
    import faiss  # type: ignore
except ImportError as e:
    raise SystemExit("Install dependencies first: pip install -r requirements.txt") from e

from sentence_transformers import SentenceTransformer

from sample_data import FUND_DOCUMENTS


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    text: str
    fund: str
    doc_type: str
    as_of: str
    chunk_id: int = 0


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_documents(documents: List[dict], max_words: int = 60) -> List[Chunk]:
    """Split documents into overlapping-ish paragraph chunks with metadata."""
    chunks: List[Chunk] = []
    cid = 0
    for doc in documents:
        # Split on blank lines / sentences, then pack into word-limited chunks.
        paragraphs = [p.strip() for p in doc["text"].split("\n") if p.strip()]
        buffer: List[str] = []
        word_count = 0
        for para in paragraphs:
            words = para.split()
            if word_count + len(words) > max_words and buffer:
                chunks.append(
                    Chunk(
                        text=" ".join(buffer),
                        fund=doc["fund"],
                        doc_type=doc["doc_type"],
                        as_of=doc["as_of"],
                        chunk_id=cid,
                    )
                )
                cid += 1
                buffer, word_count = [], 0
            buffer.append(para)
            word_count += len(words)
        if buffer:
            chunks.append(
                Chunk(
                    text=" ".join(buffer),
                    fund=doc["fund"],
                    doc_type=doc["doc_type"],
                    as_of=doc["as_of"],
                    chunk_id=cid,
                )
            )
            cid += 1
    return chunks


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
class VectorStore:
    """Thin FAISS wrapper with cosine similarity and metadata filtering."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(vecs)  # normalize -> inner product == cosine similarity
        return vecs.astype("float32")

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        vecs = self._embed([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        print(f"Indexed {len(chunks)} chunks (dim={vecs.shape[1]}).")

    def search(
        self, query: str, k: int = 3, fund: Optional[str] = None
    ) -> List[RetrievedChunk]:
        assert self.index is not None, "Call build() first."
        qvec = self._embed([query])
        # Over-fetch so metadata filtering still leaves k results.
        fetch = k * 5 if fund else k
        scores, idxs = self.index.search(qvec, min(fetch, len(self.chunks)))
        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            if fund and chunk.fund.lower() != fund.lower():
                continue
            results.append(RetrievedChunk(chunk=chunk, score=float(score)))
            if len(results) >= k:
                break
        return results


# --------------------------------------------------------------------------- #
# Answer generation
# --------------------------------------------------------------------------- #
def build_prompt(query: str, retrieved: List[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[Source {i+1} | {r.chunk.fund} | {r.chunk.doc_type} | as of {r.chunk.as_of}]\n{r.chunk.text}"
        for i, r in enumerate(retrieved)
    )
    return (
        "You are an equity research assistant for a fund management firm. "
        "Answer the question using ONLY the sources below. Cite sources like [Source 1]. "
        "If the answer is not in the sources, say so.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
    )


def synthesize_answer(query: str, retrieved: List[RetrievedChunk]) -> str:
    """Use Anthropic if available, else fall back to an extractive answer."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            import anthropic  # type: ignore

            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=400,
                messages=[{"role": "user", "content": build_prompt(query, retrieved)}],
            )
            return "".join(b.text for b in msg.content if b.type == "text")
        except Exception as e:  # noqa: BLE001
            print(f"(LLM call failed, using extractive fallback: {e})")

    # Extractive fallback: return top passages with attribution.
    lines = ["(Extractive answer — set ANTHROPIC_API_KEY for full synthesis)\n"]
    for i, r in enumerate(retrieved):
        lines.append(f"[Source {i+1}] {r.chunk.fund} ({r.chunk.doc_type}): {r.chunk.text}")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@dataclass
class RAGPipeline:
    store: VectorStore = field(default_factory=VectorStore)

    def index_corpus(self) -> None:
        chunks = chunk_documents(FUND_DOCUMENTS)
        self.store.build(chunks)

    def answer(self, query: str, k: int = 3, fund: Optional[str] = None) -> str:
        retrieved = self.store.search(query, k=k, fund=fund)
        if not retrieved:
            return "No relevant sources found."
        print("\nRetrieved sources:")
        for i, r in enumerate(retrieved):
            print(f"  [{i+1}] {r.chunk.fund:6s} | {r.chunk.doc_type:12s} | sim={r.score:.3f}")
        return synthesize_answer(query, retrieved)


def run_demo() -> None:
    pipe = RAGPipeline()
    pipe.index_corpus()

    demo_queries = [
        ("What is the expense ratio and strategy of the Contrafund?", None),
        ("Which funds have exposure to technology and AI?", None),
        ("What are the risks highlighted for the growth fund?", "FBGRX"),
    ]
    for q, fund in demo_queries:
        print("\n" + "=" * 78)
        print(f"Q: {q}" + (f"   (filtered to fund={fund})" if fund else ""))
        print("-" * 78)
        print(pipe.answer(q, fund=fund))


def run_interactive() -> None:
    pipe = RAGPipeline()
    pipe.index_corpus()
    print("\nAsk questions about the funds (Ctrl-C to quit).")
    try:
        while True:
            q = input("\n> ").strip()
            if not q:
                continue
            print(pipe.answer(q))
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fund Management RAG demo")
    parser.add_argument("--interactive", action="store_true", help="Ask your own questions")
    args = parser.parse_args()
    run_interactive() if args.interactive else run_demo()
