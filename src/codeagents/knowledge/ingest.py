"""Turn project files and uploaded documents into Chunks for the vector store.

Everything here only reads: project files are opened read-only and uploads are
processed in memory.
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable, Iterator
from pathlib import Path

from codeagents.knowledge.store import Chunk, Embedder, VectorStore

TEXT_EXTENSIONS = {".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json"}
DOC_EXTENSIONS = TEXT_EXTENSIONS | {".pdf"}
SKIP_DIRS = {"venv", "env", "__pycache__", "node_modules", "site-packages", "dist", "build", "htmlcov"}
SKIP_FILES = {"package-lock.json"}
MAX_FILE_BYTES = 500_000
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Called with (fraction complete, status message).
ProgressFn = Callable[[float, str], None]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into windows of at most `size` characters that overlap by
    about `overlap`, preferring to break at a newline so code and paragraphs
    stay intact.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Break at the last newline in the back half of the window, so each
            # step still advances by more than the overlap.
            newline = text.rfind("\n", start + size // 2, end)
            if newline != -1:
                end = newline
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def extract_text(name: str, data: bytes) -> str:
    """Plain text from a file's bytes: PDFs via pypdf, everything else decoded
    as UTF-8. Line endings are normalised to "\\n" so Windows (CRLF) files
    don't leave stray carriage returns in passages shown to the model.
    """
    if Path(name).suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def iter_project_files(root: Path) -> Iterator[Path]:
    """Indexable files under `root`, skipping hidden folders (.git, .venv, …),
    dependency/build folders, and anything too large to be useful.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path.suffix.lower() not in DOC_EXTENSIONS or filename in SKIP_FILES:
                continue
            try:
                if path.stat().st_size <= MAX_FILE_BYTES:
                    yield path
            except OSError:
                continue


def load_directory(root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in iter_project_files(root):
        try:
            text = extract_text(path.name, path.read_bytes())
        except Exception:  # unreadable or corrupt file: skip it rather than abort the whole index
            continue
        chunks.extend(Chunk(text=piece, source=str(path)) for piece in chunk_text(text))
    return chunks


def upload_source(name: str) -> str:
    return f"upload:{name}"


def load_upload(name: str, data: bytes) -> list[Chunk]:
    return [Chunk(text=piece, source=upload_source(name)) for piece in chunk_text(extract_text(name, data))]


def add_to_store(
    store: VectorStore,
    chunks: list[Chunk],
    embedder: Embedder,
    *,
    batch_size: int = 32,
    progress: ProgressFn | None = None,
) -> int:
    """Embed `chunks` in batches and add them to `store`. Returns the number added."""
    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        store.add(batch, embedder([c.text for c in batch]))
        if progress is not None:
            done = start + len(batch)
            progress(done / total, f"Embedded {done}/{total} chunks")
    return total
