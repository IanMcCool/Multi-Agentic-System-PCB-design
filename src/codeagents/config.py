"""Central configuration for the code-suggestion pipeline.

`cli.py` and the Streamlit Settings page are the only places that read flags,
environment variables or the settings file; graph and node code always
receives an already-built `Config` so it stays easy to unit test.

Model fields hold either a plain model name or a `ModelSpec`, which pairs a
cloud model with the local model to fall back to (see `codeagents.cloud`).
"""

from __future__ import annotations

from dataclasses import dataclass

from codeagents.cloud import ModelSpec


@dataclass
class Config:
    coder_model: str | ModelSpec = "qwen2.5-coder:7b"
    reviewer_model: str | ModelSpec = "qwen2.5-coder:1.5b"
    router_model: str | ModelSpec = "llama3.2:latest"
    explainer_model: str | ModelSpec = "qwen2.5-coder:1.5b"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.2
    max_iterations: int = 3
    use_ruff: bool = True
    explain: bool = False
    session: str | None = None
