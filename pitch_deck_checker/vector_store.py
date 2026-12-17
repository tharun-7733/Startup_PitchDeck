"""Local sentence-transformers embedding + FAISS vector index for slide chunks."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch  # noqa: F401 - import before faiss to avoid macOS OpenMP conflict
import faiss

from pitch_deck_checker.models import Chunk, RetrievedChunk

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "PITCH_DECK_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


class TextEmbedder(Protocol):
    """Protocol for text embedding providers."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (N, D) float32 matrix of L2-normalized embeddings."""
        ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers embedder with L2-normalized outputs."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = (
                self._model.get_embedding_dimension()
                if hasattr(self._model, "get_embedding_dimension")
                else self._model.get_sentence_embedding_dimension()
            )
            return np.zeros((0, dim), dtype="float32")
        embeddings = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")


@lru_cache(maxsize=2)
def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformerEmbedder:
    """Return a cached SentenceTransformerEmbedder instance."""
    return SentenceTransformerEmbedder(model_name=model_name)


class FaissChunkStore:
    """In-memory FAISS IndexFlatIP store mapping vector IDs back to slide Chunks."""

    def __init__(self, embedder: TextEmbedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.index: faiss.IndexFlatIP | None = None

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index is not None else 0

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and index a list of Chunks in FAISS."""
        if not chunks:
            self.chunks = []
            self.index = None
            return

        vectors = self.embedder.encode([c.text for c in chunks])
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        faiss.normalize_L2(vectors)

        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self.chunks = list(chunks)

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        """Retrieve top_k chunks most semantically similar to `query`."""
        if self.index is None or self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        q_vec = self.embedder.encode([query])
        q_vec = np.ascontiguousarray(q_vec, dtype="float32")
        faiss.normalize_L2(q_vec)

        scores, indices = self.index.search(q_vec, k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results

    def search_multi(
        self,
        queries: Sequence[str],
        top_k_per_query: int = 8,
    ) -> list[RetrievedChunk]:
        """Run multiple semantic queries and deduplicate chunks keeping max score."""
        best_by_id: dict[str, RetrievedChunk] = {}
        for query in queries:
            for item in self.search(query, top_k=top_k_per_query):
                cid = item.chunk.chunk_id
                if cid not in best_by_id or item.score > best_by_id[cid].score:
                    best_by_id[cid] = item
        return sorted(best_by_id.values(), key=lambda r: r.score, reverse=True)

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        if self.index is None:
            raise ValueError("Cannot save an empty FAISS store.")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "index.faiss"))
        payload = [chunk.model_dump() for chunk in self.chunks]
        (out_dir / "chunks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, embedder: TextEmbedder) -> "FaissChunkStore":
        """Load a previously persisted FAISS index and chunk metadata."""
        in_dir = Path(directory)
        store = cls(embedder=embedder)
        store.index = faiss.read_index(str(in_dir / "index.faiss"))
        raw_chunks = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
        store.chunks = [Chunk(**item) for item in raw_chunks]
        return store
