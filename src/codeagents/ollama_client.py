"""Thin helpers around the `ollama` client: listing installed models and embedding text."""

from __future__ import annotations

import numpy as np
import ollama

from codeagents.knowledge.store import Embedder


def list_installed_models(base_url: str, timeout: float = 5.0) -> list[str]:
    """Names of the models installed on the Ollama server (what `ollama list` shows)."""
    client = ollama.Client(host=base_url, timeout=timeout)
    return sorted(m.model for m in client.list().models if m.model)


def make_embedder(model: str, base_url: str) -> Embedder:
    """An Embedder that turns a batch of texts into a (len(texts), dim) float32 matrix."""

    def embed(texts: list[str]) -> np.ndarray:
        client = ollama.Client(host=base_url)
        return np.asarray(client.embed(model=model, input=texts).embeddings, dtype=np.float32)

    return embed
