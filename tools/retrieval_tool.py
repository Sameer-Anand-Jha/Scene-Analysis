"""
tools/retrieval_tool.py
FAISS-backed knowledge retrieval tool.
IndexFlatIP + L2-normalised embeddings (cosine similarity) —
identical in spirit to the author's existing RAG pipeline.
"""

from __future__ import annotations

import os
import glob
from pathlib import Path
from typing import List, Tuple

import numpy as np
from langchain.tools import Tool
from sentence_transformers import SentenceTransformer
import faiss


# ─── Configuration ────────────────────────────────────────────────────────────

KB_DIR = Path(__file__).parent.parent / "kb"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 400       # characters per chunk
CHUNK_OVERLAP = 80     # character overlap between chunks
TOP_K = 3


# ─── Text chunking ────────────────────────────────────────────────────────────

def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 30]


# ─── FAISS store ──────────────────────────────────────────────────────────────

class FAISSKnowledgeStore:
    """
    Mirrors the author's existing FAISS pattern:
      - IndexFlatIP for inner-product search
      - L2-normalised embeddings → cosine similarity
    """

    def __init__(self):
        self._embedder: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: List[str] = []
        self._sources: List[str] = []
        self._built = False

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            print(f"[RetrievalTool] Loading sentence-transformer: {EMBED_MODEL}")
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def _embed(self, texts: List[str]) -> np.ndarray:
        embedder = self._get_embedder()
        vecs = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # L2 normalise → inner-product == cosine similarity
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        return (vecs / norms).astype(np.float32)

    def build_from_kb(self, kb_dir: Path = KB_DIR) -> None:
        """Ingest all .txt files in kb_dir and build the FAISS index."""
        txt_files = glob.glob(str(kb_dir / "*.txt"))
        if not txt_files:
            print(f"[RetrievalTool] WARNING: No .txt files found in {kb_dir}")
            return

        all_chunks: List[str] = []
        all_sources: List[str] = []

        for fpath in txt_files:
            fname = os.path.basename(fpath)
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            chunks = _chunk_text(text)
            all_chunks.extend(chunks)
            all_sources.extend([fname] * len(chunks))
            print(f"[RetrievalTool] Ingested {fname}: {len(chunks)} chunks")

        print(f"[RetrievalTool] Building FAISS index over {len(all_chunks)} chunks…")
        embeddings = self._embed(all_chunks)
        dim = embeddings.shape[1]

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self._index = index
        self._chunks = all_chunks
        self._sources = all_sources
        self._built = True
        print("[RetrievalTool] FAISS index ready.")

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, str, float]]:
        """
        Returns list of (chunk_text, source_filename, cosine_score).
        Auto-builds index on first call.
        """
        if not self._built:
            self.build_from_kb()

        if not self._chunks:
            return [("No knowledge base entries found.", "none", 0.0)]

        q_vec = self._embed([query])
        scores, indices = self._index.search(q_vec, min(top_k, len(self._chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self._chunks[idx], self._sources[idx], float(score)))
        return results


# Singleton store — built once per process
_store = FAISSKnowledgeStore()


# ─── LangChain Tool wrapper ───────────────────────────────────────────────────

def _retrieval_func(query: str) -> str:
    results = _store.retrieve(query)
    if not results:
        return "No relevant information found in the local knowledge base."

    lines = ["[Knowledge Base Results]"]
    for i, (chunk, source, score) in enumerate(results, 1):
        lines.append(f"\n--- Result {i} (source: {source}, similarity: {score:.3f}) ---")
        lines.append(chunk)
    return "\n".join(lines)


retrieval_tool = Tool(
    name="knowledge_retrieval_tool",
    func=_retrieval_func,
    description=(
        "Searches a local FAISS knowledge base using semantic similarity. "
        "Use this tool when the question requires factual background knowledge, "
        "domain-specific context, or information that might be in the knowledge base. "
        "Input: a natural language query string. "
        "Output: top-3 most relevant knowledge base passages with similarity scores."
    ),
)
