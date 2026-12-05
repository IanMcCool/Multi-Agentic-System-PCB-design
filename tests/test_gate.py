"""Unit tests for the deterministic verification gate.

No mocking needed — this module never calls an LLM or touches disk (ruff
runs over stdin), so these tests exercise the real code paths.
"""

from __future__ import annotations

import shutil

import pytest

from codeagents.verify.gate import check_syntax, verify_python_code

RUFF_INSTALLED = shutil.which("ruff") is not None


def test_valid_code_passes():
    result = verify_python_code("def greet(name):\n    return f'hello {name}'\n")
    assert result.ok
    assert result.errors == []


def test_syntax_error_is_caught():
    result = verify_python_code("def broken(:\n    pass\n")
    assert not result.ok
    assert any("SyntaxError" in e for e in result.errors)


def test_syntax_error_short_circuits_before_lint():
    # Even with use_ruff=True, a syntax error should return immediately
    # without attempting to lint.
    result = verify_python_code("def broken(:\n    pass\n", use_ruff=True)
    assert not result.ok
    assert len(result.errors) == 1


def test_lint_disabled_skips_ruff_even_if_installed():
    # An unused import would normally be flagged by ruff; with use_ruff=False
    # it should pass since only syntax/compile checks run.
    code = "import os\n\ndef f():\n    return 1\n"
    result = verify_python_code(code, use_ruff=False)
    assert result.ok


@pytest.mark.skipif(not RUFF_INSTALLED, reason="ruff not installed on PATH")
def test_ruff_flags_unused_import():
    code = "import os\n\ndef f():\n    return 1\n"
    result = verify_python_code(code, use_ruff=True)
    assert not result.ok
    assert any("F401" in e or "unused" in e.lower() for e in result.errors)


@pytest.mark.skipif(not RUFF_INSTALLED, reason="ruff not installed on PATH")
def test_ruff_clean_code_passes():
    code = "def add(a, b):\n    return a + b\n"
    result = verify_python_code(code, use_ruff=True)
    assert result.ok
    assert result.errors == []


def test_check_syntax_accepts_fragments_a_full_compile_rejects():
    fragment = "if not items:\n    return None\n"
    assert check_syntax(fragment) == []
    assert not verify_python_code(fragment, use_ruff=False).ok


def test_check_syntax_reports_parse_errors():
    assert check_syntax("def broken(:\n    pass\n")[0].startswith("SyntaxError")
