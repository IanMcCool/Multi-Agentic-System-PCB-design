"""Deterministic, non-LLM verification of a Python code suggestion.

Everything here operates on an in-memory string. Nothing is ever written to
disk: ruff is invoked as a subprocess reading the code from stdin, so a
verification pass leaves no trace on the user's filesystem.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class VerificationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)


def _ruff_available() -> bool:
    return shutil.which("ruff") is not None


def _run_ruff_stdin(code: str) -> list[str]:
    """Run `ruff check` against the code via stdin. Returns human-readable
    error strings, or a single diagnostic string if ruff itself fails to run.
    Never writes the code to disk.
    """
    try:
        proc = subprocess.run(
            [
                "ruff",
                "check",
                "--stdin-filename=suggestion.py",
                "--select=E,F",
                "--output-format=concise",
                "-",
            ],
            input=code,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,  # ruff exits 1 on lint findings; not a failure to raise on
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"ruff invocation failed: {exc}"]

    # ruff exits 0 with no issues (printing an "All checks passed!" banner,
    # not a diagnostic) and 1 when it found lint issues (one per line).
    if proc.returncode == 0:
        return []
    if proc.returncode != 1:
        return [f"ruff exited with code {proc.returncode}: {proc.stderr.strip()}"]

    output = proc.stdout.strip()
    if not output:
        return []
    return [line for line in output.splitlines() if line.strip()]


def check_syntax(code: str) -> list[str]:
    """Parse-only check. Suits code fragments (e.g. part of a function body,
    which may contain a bare `return`) that wouldn't survive a full compile.
    """
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]
    return []


def verify_python_code(code: str, use_ruff: bool = True) -> VerificationResult:
    """Run the deterministic verification gate on a Python code string.

    1. `ast.parse`: syntax check. Short-circuits on failure since nothing
       downstream is meaningful for code that doesn't parse.
    2. `compile()`: catches a handful of issues `ast.parse` doesn't.
    3. Optional `ruff check` via stdin (E/F categories only, i.e. roughly
       pyflakes-equivalent), skipped gracefully if ruff isn't installed.
    """
    errors = check_syntax(code)
    if errors:
        return VerificationResult(ok=False, errors=errors)

    try:
        compile(code, "<codeagents-suggestion>", "exec")
    except Exception as exc:  # noqa: BLE001 - surface any compile-time failure
        errors.append(f"CompileError: {exc}")

    if use_ruff and _ruff_available():
        errors.extend(_run_ruff_stdin(code))

    return VerificationResult(ok=len(errors) == 0, errors=errors)
