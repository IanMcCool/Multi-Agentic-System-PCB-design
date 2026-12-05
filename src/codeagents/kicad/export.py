"""Exporting deliverables from a generated schematic with `kicad-cli`.

Each helper returns the file it produced, or None with a reason, so a missing
optional deliverable (say the PDF) never fails a whole design run.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from codeagents.kicad.install import KicadInstall


def _run(command: list[str], timeout: float) -> tuple[bool, str]:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "").strip()[:300]
    return True, ""


def export_svg(install: KicadInstall, schematic: Path, out_dir: Path, timeout: float = 120) -> tuple[Path | None, str]:
    """SVG of the schematic, for previewing it in the UI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(install.cli), "sch", "export", "svg",
        "--no-background-color", "--exclude-drawing-sheet",
        "--output", str(out_dir), str(schematic),
    ]
    ok, error = _run(command, timeout)
    if not ok:
        return None, error
    candidates = sorted(out_dir.glob("*.svg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return (candidates[0], "") if candidates else (None, "kicad-cli reported success but wrote no SVG")


def export_pdf(
    install: KicadInstall, schematic: Path, out_path: Path, timeout: float = 120
) -> tuple[Path | None, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(install.cli), "sch", "export", "pdf", "--output", str(out_path), str(schematic)]
    ok, error = _run(command, timeout)
    return (out_path if ok and out_path.exists() else None, error)


def export_bom_csv(
    install: KicadInstall, schematic: Path, out_path: Path, timeout: float = 120
) -> tuple[Path | None, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(install.cli), "sch", "export", "bom",
        "--fields", "Reference,Value,Footprint,Description,${QUANTITY}",
        "--group-by", "Value,Footprint",
        "--output", str(out_path), str(schematic),
    ]
    ok, error = _run(command, timeout)
    return (out_path if ok and out_path.exists() else None, error)


def export_netlist(
    install: KicadInstall, schematic: Path, out_path: Path, timeout: float = 120
) -> tuple[Path | None, str]:
    """KiCad's own netlist export, as a cross-check on the one SKiDL wrote."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(install.cli), "sch", "export", "netlist", "--output", str(out_path), str(schematic)]
    ok, error = _run(command, timeout)
    return (out_path if ok and out_path.exists() else None, error)
