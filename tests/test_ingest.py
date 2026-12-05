"""Tests for turning files and uploads into chunks."""

from __future__ import annotations

import numpy as np

from codeagents.knowledge.ingest import add_to_store, chunk_text, iter_project_files, load_directory, load_upload
from codeagents.knowledge.store import Chunk, VectorStore


def test_short_text_is_one_chunk():
    assert chunk_text("hello world") == ["hello world"]


def test_blank_text_has_no_chunks():
    assert chunk_text("   \n  ") == []


def test_long_text_is_split_with_overlap_and_full_coverage():
    text = "\n".join(f"line {i:03d}" for i in range(300))
    chunks = chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].startswith("line 000")
    assert chunks[-1].endswith("line 299")
    # consecutive chunks share some text
    assert chunks[0].splitlines()[-1] in chunks[1]


def test_text_without_newlines_still_splits():
    chunks = chunk_text("x" * 1000, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    assert sum(len(c) for c in chunks) >= 1000


def test_iter_project_files_skips_hidden_dependency_and_binary_files(tmp_path):
    (tmp_path / "app.py").write_text("print(1)")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Guide")
    for skipped in (".venv", ".git", "node_modules", "__pycache__"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "x.py").write_text("print(2)")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")
    found = sorted(p.relative_to(tmp_path).as_posix() for p in iter_project_files(tmp_path))
    assert found == ["app.py", "docs/guide.md"]


def test_load_directory_labels_chunks_with_their_file(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    return 1\n")
    chunks = load_directory(tmp_path)
    assert chunks == [Chunk(text="def a():\n    return 1", source=str(tmp_path / "a.py"))]


def test_load_upload_uses_an_upload_source():
    chunks = load_upload("notes.md", b"# Notes\nremember this")
    assert chunks[0].source == "upload:notes.md"
    assert "remember this" in chunks[0].text


def test_add_to_store_embeds_in_batches_and_reports_progress():
    batches: list[int] = []
    progress: list[float] = []

    def embedder(texts):
        batches.append(len(texts))
        return np.ones((len(texts), 3))

    chunks = [Chunk(f"c{i}", "s") for i in range(70)]
    store = VectorStore()
    assert add_to_store(store, chunks, embedder, batch_size=32, progress=lambda f, _: progress.append(f)) == 70
    assert batches == [32, 32, 6]
    assert len(store) == 70
    assert progress[-1] == 1.0
