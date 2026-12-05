"""codeagents CLI entrypoint."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from pathlib import Path

import typer
from rich.console import Console
from rich.syntax import Syntax

from codeagents.config import Config
from codeagents.graph.build import build_graph
from codeagents.graph.state import initial_state
from codeagents.paths import SESSIONS_DIR

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _read_prompt(prompt: str) -> str:
    """Support `codeagents -` (or a non-TTY stdin with no prompt) piping."""
    if prompt == "-":
        return sys.stdin.read()
    return prompt


@contextlib.contextmanager
def _optional_checkpointer(session: str | None) -> Iterator[object]:
    """Yield a sqlite checkpointer for --session, or None if not requested.

    The only file this tool ever writes is this one, and only under its own
    state directory in the user's home folder — never into the project the
    user is asking about. Requires the `codeagents[session]` extra
    (`langgraph-checkpoint-sqlite`); a clear error is raised if missing.
    """
    if session is None:
        yield None
        return

    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise typer.BadParameter(
            "--session requires the optional dependency: pip install 'codeagents[session]'"
        ) from exc

    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    db_path = SESSIONS_DIR / f"{session}.sqlite"
    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        yield checkpointer


@app.command()
def main(
    prompt: str = typer.Argument(..., help="What you want the agents to do. Use '-' to read from stdin."),
    file: Path | None = typer.Option(
        None, "--file", "-f", help="Existing source file to use as read-only context."
    ),
    explain: bool = typer.Option(False, "--explain", help="Add a plain-English explanation after the code."),
    session: str | None = typer.Option(
        None, "--session", help="Persist state under this name for follow-ups (writes only to ~/.codeagents/sessions/)."
    ),
    max_iterations: int = typer.Option(
        3, "--max-iterations", envvar="CODEAGENTS_MAX_ITERATIONS", help="Cap on generate/verify/review retries."
    ),
    coder_model: str = typer.Option(
        "qwen2.5-coder:7b", "--coder-model", envvar="CODEAGENTS_CODER_MODEL", help="Model used to draft code."
    ),
    reviewer_model: str = typer.Option(
        "qwen2.5-coder:1.5b", "--reviewer-model", envvar="CODEAGENTS_REVIEWER_MODEL", help="Model used to critique."
    ),
    ollama_base_url: str = typer.Option(
        "http://localhost:11434", "--ollama-base-url", envvar="CODEAGENTS_OLLAMA_URL", help="Ollama server URL."
    ),
    temperature: float = typer.Option(
        0.2, "--temperature", envvar="CODEAGENTS_TEMPERATURE", help="Sampling temperature."
    ),
    no_lint: bool = typer.Option(False, "--no-lint", help="Skip ruff, syntax-only verification."),
) -> None:
    """Suggest Python code with a small local multi-agent pipeline.

    codeagents never edits files, runs commands, or makes commits — it only
    reads your prompt (and optional --file context) and prints a suggestion.
    """
    config = Config(
        coder_model=coder_model,
        reviewer_model=reviewer_model,
        ollama_base_url=ollama_base_url,
        temperature=temperature,
        max_iterations=max_iterations,
        use_ruff=not no_lint,
        explain=explain,
        session=session,
    )

    resolved_prompt = _read_prompt(prompt)

    file_context: str | None = None
    if file is not None:
        try:
            file_context = file.read_text(encoding="utf-8")
        except OSError as exc:
            console.print(f"[red]Could not read {file}: {exc}[/red]")
            raise typer.Exit(code=1) from exc

    state = initial_state(
        resolved_prompt,
        file_context=file_context,
        file_path=str(file) if file else None,
        max_iterations=max_iterations,
    )

    console.print("[dim]codeagents is thinking locally - no data leaves this machine.[/dim]\n")
    try:
        with _optional_checkpointer(session) as checkpointer:
            graph = build_graph(config, sink=lambda text: console.print(text, end=""), checkpointer=checkpointer)
            invoke_config = {"configurable": {"thread_id": session}} if session else None
            final_state = graph.invoke(state, config=invoke_config)
    except Exception as exc:
        console.print(f"\n[red]codeagents failed: {exc}[/red]")
        console.print("[dim]Is 'ollama serve' running, and are the configured models pulled?[/dim]")
        raise typer.Exit(code=1) from exc

    console.print("\n")
    final_code = final_state.get("extracted_code") or ""
    if final_code:
        console.print(Syntax(final_code, "python", theme="monokai", word_wrap=True))
    if final_state.get("warning"):
        console.print(f"WARNING: {final_state['warning']}", style="yellow", markup=False)
    if final_state.get("explanation"):
        console.print("\n[bold]Explanation:[/bold]")
        console.print(final_state["explanation"])


def run() -> None:
    """Console-script entrypoint (see [project.scripts] in pyproject.toml)."""
    app()


if __name__ == "__main__":
    run()
