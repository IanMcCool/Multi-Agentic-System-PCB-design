"""Optional web search for the data retrieval agent, via DuckDuckGo (no API key).

This is the one feature that sends anything off the machine — the user's
question goes to DuckDuckGo — so it stays off unless enabled in Settings.
"""

from __future__ import annotations

from codeagents.knowledge.store import Chunk


def web_search_available() -> bool:
    try:
        import ddgs  # noqa: F401
    except ImportError:
        return False
    return True


def search_web(query: str, max_results: int = 4) -> list[Chunk]:
    from ddgs import DDGS

    chunks: list[Chunk] = []
    for result in DDGS().text(query, max_results=max_results) or []:
        url = result.get("href") or result.get("url") or ""
        title = result.get("title") or url
        body = result.get("body") or ""
        if title or body:
            chunks.append(Chunk(text=f"{title}\n{body}".strip(), source=url or title))
    return chunks
