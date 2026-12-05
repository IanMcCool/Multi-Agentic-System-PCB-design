"""CLI-level tests.

`build_graph` is patched so no live Ollama server is needed. A key
regression test here asserts that codeagents never opens a file for
writing anywhere during a run — the tool's core "no side effects" promise.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from codeagents.cli import app

runner = CliRunner()


def _fake_graph(final_output: str = "def f():\n    return 1", extracted_code: str = "def f():\n    return 1"):
    class FakeGraph:
        def invoke(self, state, config=None):
            return {**state, "final_output": final_output, "extracted_code": extracted_code}

    return FakeGraph()


def test_cli_generate_mode_prints_code():
    with patch("codeagents.cli.build_graph", return_value=_fake_graph()):
        result = runner.invoke(app, ["write a function"])
    assert result.exit_code == 0
    assert "def f" in result.stdout


def test_cli_reads_file_context(tmp_path: Path):
    sample = tmp_path / "sample.py"
    sample.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    with patch("codeagents.cli.build_graph", return_value=_fake_graph()) as mock_build:
        result = runner.invoke(app, ["review this", "--file", str(sample)])

    assert result.exit_code == 0
    mock_build.assert_called_once()


def test_cli_missing_file_errors_cleanly(tmp_path: Path):
    missing = tmp_path / "does_not_exist.py"
    result = runner.invoke(app, ["review this", "--file", str(missing)])
    assert result.exit_code == 1


def test_cli_never_opens_a_file_for_writing(tmp_path: Path):
    """Regression test for the zero-side-effects requirement: no code path
    in a normal codeagents invocation should ever write to disk.
    """
    sample = tmp_path / "sample.py"
    sample.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    import builtins

    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"codeagents attempted to open {file!r} in write mode {mode!r}")
        return real_open(file, mode, *args, **kwargs)

    with patch("codeagents.cli.build_graph", return_value=_fake_graph()), patch("builtins.open", guarded_open):
        result = runner.invoke(app, ["review this", "--file", str(sample)])

    assert result.exit_code == 0
