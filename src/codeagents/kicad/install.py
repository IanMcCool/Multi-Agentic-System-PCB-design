"""Finding the local KiCad installation.

Everything the design pipeline verifies (ERC, netlist and BOM export, the
schematic preview) is done by KiCad's own `kicad-cli`, so the app needs to
know where KiCad lives and which major version it is: SKiDL picks symbol
libraries per version (`KICAD9_SYMBOL_DIR` for KiCad 9, and a matching
`KICAD9` tool constant).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from glob import glob
from pathlib import Path

_WINDOWS_GLOBS = (
    r"C:\Program Files\KiCad\*\bin\kicad-cli.exe",
    r"C:\Program Files (x86)\KiCad\*\bin\kicad-cli.exe",
)
_OTHER_CANDIDATES = (
    "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
    "/usr/bin/kicad-cli",
    "/usr/local/bin/kicad-cli",
)
_SHARE_CANDIDATES = ("share/kicad", "../share/kicad", "../Resources/share/kicad")


@dataclass(frozen=True)
class KicadInstall:
    cli: Path
    symbol_dir: Path
    footprint_dir: Path | None
    major: int

    @property
    def skidl_tool(self) -> str:
        """The SKiDL tool constant matching this KiCad, e.g. "KICAD9"."""
        return f"KICAD{self.major}"

    def skidl_env(self) -> dict[str, str]:
        """Environment telling SKiDL where this version's libraries are."""
        env = {f"KICAD{self.major}_SYMBOL_DIR": str(self.symbol_dir)}
        if self.footprint_dir is not None:
            env[f"KICAD{self.major}_FOOTPRINT_DIR"] = str(self.footprint_dir)
        return env


def _version_sort_key(path: str) -> tuple[float, str]:
    match = re.search(r"KiCad[\\/](\d+(?:\.\d+)?)", path, re.IGNORECASE)
    return (float(match.group(1)) if match else 0.0, path)


def _candidate_clis(explicit: str = "") -> list[Path]:
    if explicit:
        return [Path(explicit)]
    found: list[Path] = []
    on_path = shutil.which("kicad-cli")
    if on_path:
        found.append(Path(on_path))
    for pattern in _WINDOWS_GLOBS:
        found.extend(Path(p) for p in sorted(glob(pattern), key=_version_sort_key, reverse=True))
    found.extend(Path(p) for p in _OTHER_CANDIDATES)
    return found


def _share_dir(cli: Path) -> Path | None:
    for relative in _SHARE_CANDIDATES:
        candidate = (cli.parent.parent / relative).resolve()
        if (candidate / "symbols").is_dir():
            return candidate
    for candidate in (Path("/usr/share/kicad"), Path("/usr/local/share/kicad")):
        if (candidate / "symbols").is_dir():
            return candidate
    return None


def _detect_major(cli: Path) -> int | None:
    """Major version from the install path, falling back to `kicad-cli version`."""
    match = re.search(r"KiCad[\\/](\d+)", str(cli), re.IGNORECASE)
    if match:
        return int(match.group(1))
    try:
        proc = subprocess.run([str(cli), "version"], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+)\.", proc.stdout.strip())
    return int(match.group(1)) if match else None


def find_kicad(explicit_cli: str = "", symbol_dir_override: str = "") -> KicadInstall | None:
    """Locate KiCad, or None if it isn't installed where we can see it."""
    for cli in _candidate_clis(explicit_cli):
        if not cli.is_file():
            continue
        major = _detect_major(cli)
        if major is None:
            continue
        share = _share_dir(cli)
        symbols = Path(symbol_dir_override) if symbol_dir_override else (share / "symbols" if share else None)
        if symbols is None or not symbols.is_dir():
            continue
        footprints = share / "footprints" if share and (share / "footprints").is_dir() else None
        return KicadInstall(cli=cli, symbol_dir=symbols, footprint_dir=footprints, major=major)
    return None
