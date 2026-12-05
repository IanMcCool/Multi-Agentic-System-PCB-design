"""Assembling and running the SKiDL script that produces the KiCad files.

The agent only writes the circuit itself. This module wraps it in a fixed
preamble (imports, the right KiCad tool) and epilogue (ERC, netlist, BOM and
schematic generation with known filenames), so a whole class of mistakes —
forgetting an import, calling the wrong generator, writing files somewhere
unexpected — can't happen at all.

The assembled script runs in a separate, isolated interpreter, in its own
directory, under a timeout, with only the environment it needs.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from codeagents.kicad.install import KicadInstall

SCRIPT_NAME = "design.py"
# SKiDL names the schematic after the script, so this is what we get.
SCHEMATIC_NAME = "design.kicad_sch"
NETLIST_NAME = "design.net"
BOM_XML_NAME = "design.xml"

_PREAMBLE = """# Written by codeagents. Imports and the output stage are fixed; the circuit is the agent's.
from skidl import *

set_default_tool({tool})

"""

_EPILOGUE = """

# --- fixed output stage, added by codeagents ---
ERC()
generate_netlist(file_="{netlist}")
generate_xml(file_="{bom}")

# SKiDL places and routes the schematic with a randomised algorithm that fails
# outright on maybe one run in five, for input it drew fine a moment earlier.
# Retrying costs a second and usually works; the netlist and BOM above are
# already written and don't depend on it.
for _attempt in range({schematic_attempts}):
    try:
        generate_schematic()
        break
    except Exception as _exc:
        print("codeagents: schematic attempt %d failed (%s)" % (_attempt + 1, type(_exc).__name__))
"""
SCHEMATIC_ATTEMPTS = 4
SCHEMATIC_NOTE = (
    "SKiDL's schematic placer failed on every attempt, so there's no .kicad_sch to open or check with ERC. "
    "The netlist and BOM were still written: KiCad can import the netlist straight into a board. This is a "
    "SKiDL limitation, not a problem with the circuit - designing again usually works."
)

# Environment the child needs; nothing else is passed through. The Windows
# entries past the obvious ones matter more than they look: without
# SYSTEMDRIVE, PROGRAMDATA and friends, library code that expands
# "%SystemDrive%\..." paths creates literal `%SystemDrive%` folders in the
# working directory, which here is the user's output folder.
_ENV_PASSTHROUGH = (
    "PATH", "PATHEXT", "COMSPEC", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR",
    "TEMP", "TMP", "TMPDIR", "HOME", "HOMEDRIVE", "HOMEPATH", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "ALLUSERSPROFILE", "PUBLIC",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES", "PROGRAMW6432",
    "USERNAME", "USERDOMAIN", "COMPUTERNAME",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL",
)


@dataclass(frozen=True)
class PartRef:
    lib: str
    name: str
    line: int


@dataclass
class RunResult:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    workdir: Path | None = None
    script_path: Path | None = None
    schematic: Path | None = None
    netlist: Path | None = None
    bom_xml: Path | None = None
    problems: list[str] = field(default_factory=list)
    # Something went wrong that isn't the circuit's fault, so it must not be
    # sent back to the fixing agent.
    note: str | None = None
    # SKiDL's own ERC checks the circuit (not the drawing) and is
    # deterministic, which is what lets drawing artifacts be told apart from
    # real wiring mistakes. None means it couldn't be determined.
    skidl_erc_clean: bool | None = None

    @property
    def ok(self) -> bool:
        return not self.problems and self.schematic is not None


def preamble(install: KicadInstall) -> str:
    return _PREAMBLE.format(tool=install.skidl_tool)


def assemble_script(code: str, install: KicadInstall) -> tuple[str, int]:
    """The full script, plus how many lines precede the agent's own code."""
    head = preamble(install)
    tail = _EPILOGUE.format(
        netlist=NETLIST_NAME, bom=BOM_XML_NAME, schematic_attempts=SCHEMATIC_ATTEMPTS
    )
    return head + code.rstrip() + tail, head.count("\n")


_SKIDL_ERC_CLEAN = "no errors or warnings found while running erc"
_SKIDL_ERC_FOUND = re.compile(r"(\d+)\s+(errors|warnings) found while running erc", re.IGNORECASE)


def parse_skidl_erc(output: str) -> bool | None:
    """Whether SKiDL's own ERC on the circuit was clean, from the run output."""
    lowered = output.lower()
    if _SKIDL_ERC_CLEAN in lowered:
        return True
    counts = [int(match.group(1)) for match in _SKIDL_ERC_FOUND.finditer(output)]
    if counts:
        return not any(counts)
    return None


def classify_outputs(result: RunResult, offset: int) -> RunResult:
    """Decide whether a finished run is a success, the agent's problem, or ours.

    A missing schematic with a netlist beside it means SKiDL's placer gave up,
    which the circuit can do nothing about: it becomes a note, never a problem
    to send back to the fixing agent.
    """
    result.skidl_erc_clean = parse_skidl_erc(f"{result.stdout}\n{result.stderr}")
    if result.schematic is not None:
        return result
    if result.netlist is not None:
        result.note = SCHEMATIC_NOTE
    else:
        result.problems = summarise_failure(result, offset)
    return result


def part_ref_from_call(node: ast.Call) -> tuple[str, str] | None:
    """(library, symbol) from a `Part(...)` call, if both are plain strings."""
    if not (isinstance(node.func, ast.Name) and node.func.id == "Part"):
        return None
    values: list[str | None] = []
    for arg in node.args[:2]:
        values.append(arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None)
    keywords = {kw.arg: kw.value for kw in node.keywords}
    for index, key in enumerate(("lib", "name")):
        if index < len(values) and values[index] is not None:
            continue
        value = keywords.get(key)
        text = value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None
        if index < len(values):
            values[index] = text
        else:
            values.append(text)
    if len(values) == 2 and values[0] and values[1]:
        return values[0], values[1]
    return None


def extract_part_refs(code: str) -> list[PartRef]:
    """Every `Part("Lib", "Symbol")` the script asks for, so the symbols can be
    checked against the real libraries before anything runs.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    refs: list[PartRef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            ref = part_ref_from_call(node)
            if ref is not None:
                refs.append(PartRef(lib=ref[0], name=ref[1], line=node.lineno))
    return refs


def relabel_traceback(text: str, offset: int) -> str:
    """Rewrite line numbers in a traceback to match the agent's own code."""

    def replace(match: re.Match[str]) -> str:
        line = int(match.group(1))
        return f'File "your code", line {line - offset}' if line > offset else match.group(0)

    return re.sub(rf'File "[^"]*{re.escape(SCRIPT_NAME)}", line (\d+)', replace, text)


def summarise_failure(result: RunResult, offset: int) -> list[str]:
    """What to tell the fixing agent when the script didn't produce a schematic."""
    if result.timed_out:
        return ["The script didn't finish in time. Avoid loops that could run forever."]
    combined = relabel_traceback(f"{result.stdout}\n{result.stderr}".strip(), offset)
    lines = [line for line in combined.splitlines() if line.strip()]
    # SKiDL reports its own problems as ERROR lines; a crash ends in a traceback.
    skidl_errors = [line.strip() for line in lines if line.strip().startswith("ERROR")]
    if skidl_errors:
        return skidl_errors[:10]
    return lines[-15:] if lines else [f"The script exited with code {result.returncode} and said nothing."]


def _child_env(install: KicadInstall) -> dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_PASSTHROUGH if key in os.environ}
    env.update(install.skidl_env())
    return env


def run_skidl(
    code: str,
    workdir: Path,
    install: KicadInstall,
    timeout: float = 90,
    python: str | None = None,
) -> RunResult:
    """Run the agent's circuit and collect whatever KiCad files it produced."""
    workdir.mkdir(parents=True, exist_ok=True)
    # Clear last attempt's outputs, or a crash this time would silently pass
    # off the previous attempt's schematic as this one's.
    for stale in (SCHEMATIC_NAME, NETLIST_NAME, BOM_XML_NAME):
        (workdir / stale).unlink(missing_ok=True)
    script, offset = assemble_script(code, install)
    script_path = workdir / SCRIPT_NAME
    script_path.write_text(script, encoding="utf-8")

    result = RunResult(workdir=workdir, script_path=script_path)
    command = [python or sys.executable, "-I", SCRIPT_NAME]
    try:
        proc = subprocess.run(
            command,
            cwd=workdir,
            env=_child_env(install),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        result.returncode, result.stdout, result.stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        result.timed_out = True
        result.returncode = -1
        result.stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        result.stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        result.returncode = -1
        result.problems = [f"Couldn't run the script: {type(exc).__name__}: {exc}"]
        return result

    for attribute, filename in (
        ("schematic", SCHEMATIC_NAME),
        ("netlist", NETLIST_NAME),
        ("bom_xml", BOM_XML_NAME),
    ):
        path = workdir / filename
        setattr(result, attribute, path if path.is_file() else None)

    return classify_outputs(result, offset)
