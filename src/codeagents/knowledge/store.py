"""A small on-disk vector index for the data retrieval agent.

Brute-force cosine similarity over a numpy matrix is plenty for the
thousands-of-chunks scale of a personal project, and avoids pulling in a full
vector database. The index lives under ~/.codeagents/knowledge/ and holds only
extracted text plus embeddings — never copies of your files.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from codeagents.paths import KNOWLEDGE_DIR

_VECTORS_FILE = "vectors.npy"
_CHUNKS_FILE = "chunks.json"

# Turns a batch of texts into a (len(texts), dim) matrix of embeddings.
Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # absolute file path, "upload:<name>", or a web URL


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _atomic_write(path: Path, write: Callable[[object], None], mode: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-")
    try:
        with os.fdopen(fd, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as fh:
            write(fh)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class VectorStore:
    def __init__(self, embedding_model: str = "") -> None:
        # Which embedding model produced the vectors; querying with a different
        # model would compare vectors from unrelated spaces.
        self.embedding_model = embedding_model
        self.chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None  # (n, dim), rows L2-normalised

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def compatible_with(self, embedding_model: str) -> bool:
        """True if queries embedded with `embedding_model` can search this index."""
        return not self.chunks or self.embedding_model == embedding_model

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        normed = _normalise(np.asarray(embeddings, dtype=np.float32))
        if self._vectors is not None and self._vectors.shape[1] != normed.shape[1]:
            raise ValueError("embedding dimension mismatch; clear the index before switching embedding models")
        self._vectors = normed if self._vectors is None else np.vstack([self._vectors, normed])
        self.chunks.extend(chunks)

    def remove_sources(self, predicate: Callable[[str], bool]) -> int:
        """Drop every chunk whose source matches `predicate`. Returns how many were removed."""
        keep = [i for i, chunk in enumerate(self.chunks) if not predicate(chunk.source)]
        removed = len(self.chunks) - len(keep)
        if removed:
            self.chunks = [self.chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if keep and self._vectors is not None else None
        return removed

    def clear(self) -> None:
        self.chunks = []
        self._vectors = None
        self.embedding_model = ""

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """The `top_k` chunks most similar to the query, best first, with cosine scores."""
        if self._vectors is None or top_k <= 0:
            return []
        query = _normalise(np.asarray(query_embedding, dtype=np.float32).reshape(1, -1))[0]
        scores = self._vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def save(self, directory: Path = KNOWLEDGE_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        vectors = self._vectors if self._vectors is not None else np.zeros((0, 0), dtype=np.float32)
        meta = {
            "embedding_model": self.embedding_model,
            "chunks": [{"text": c.text, "source": c.source} for c in self.chunks],
        }
        _atomic_write(directory / _VECTORS_FILE, lambda fh: np.save(fh, vectors), "wb")
        _atomic_write(directory / _CHUNKS_FILE, lambda fh: json.dump(meta, fh), "w")

    @classmethod
    def load(cls, directory: Path = KNOWLEDGE_DIR) -> VectorStore:
        """Load a saved index; a missing or inconsistent one loads as empty."""
        store = cls()
        try:
            meta = json.loads((directory / _CHUNKS_FILE).read_text(encoding="utf-8"))
            vectors = np.load(directory / _VECTORS_FILE, allow_pickle=False)
            chunks = [Chunk(text=c["text"], source=c["source"]) for c in meta["chunks"]]
        except (OSError, ValueError, KeyError, TypeError):
            return store
        if not chunks or len(chunks) != len(vectors):
            return store
        store.embedding_model = str(meta.get("embedding_model", ""))
        store.chunks = chunks
        store._vectors = vectors.astype(np.float32)
        return store
