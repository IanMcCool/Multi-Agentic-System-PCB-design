"""Tests for the on-disk vector store."""

from __future__ import annotations

import numpy as np
import pytest

from codeagents.knowledge.store import Chunk, VectorStore


def _store() -> VectorStore:
    store = VectorStore("emb")
    store.add(
        [Chunk("alpha", "a.py"), Chunk("beta", "b.md"), Chunk("alpha-ish", "c.txt")],
        np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]),
    )
    return store


def test_search_ranks_by_cosine_similarity():
    results = _store().search(np.array([1.0, 0.0]), top_k=2)
    assert [chunk.text for chunk, _ in results] == ["alpha", "alpha-ish"]
    assert results[0][1] == pytest.approx(1.0)


def test_search_on_empty_store_returns_nothing():
    assert VectorStore().search(np.array([1.0, 0.0])) == []


def test_save_and_load_round_trip(tmp_path):
    _store().save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.embedding_model == "emb"
    assert [c.source for c in loaded.chunks] == ["a.py", "b.md", "c.txt"]
    assert loaded.search(np.array([0.0, 1.0]), top_k=1)[0][0].text == "beta"


def test_load_missing_directory_gives_empty_store(tmp_path):
    assert len(VectorStore.load(tmp_path / "missing")) == 0


def test_saving_an_empty_store_loads_as_empty(tmp_path):
    VectorStore().save(tmp_path)
    assert len(VectorStore.load(tmp_path)) == 0


def test_remove_sources():
    store = _store()
    assert store.remove_sources(lambda s: s.endswith(".py")) == 1
    assert store.sources == ["b.md", "c.txt"]
    assert store.search(np.array([1.0, 0.0]), top_k=1)[0][0].text == "alpha-ish"


def test_removing_everything_leaves_a_usable_empty_store():
    store = _store()
    store.remove_sources(lambda s: True)
    assert store.search(np.array([1.0, 0.0])) == []
    store.add([Chunk("new", "n.py")], np.array([[1.0, 0.0]]))
    assert len(store) == 1


def test_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError):
        _store().add([Chunk("x", "x.py")], np.array([[1.0, 0.0, 0.0]]))


def test_compatible_with_embedding_model():
    assert VectorStore().compatible_with("anything")
    assert _store().compatible_with("emb")
    assert not _store().compatible_with("other")


def test_clear_resets_embedding_model():
    store = _store()
    store.clear()
    assert len(store) == 0
    assert store.compatible_with("other")
