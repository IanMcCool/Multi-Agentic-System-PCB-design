"""Running KiCad's own Electrical Rules Check on a generated schematic.

This is the design pipeline's equivalent of the code pipeline's syntax/lint
gate: a deterministic, non-LLM verdict on whether the agents' work is sound.

One class of violation is filtered out as benign. SKiDL writes its own copy of
each symbol into the schematic, and those copies never byte-match KiCad's
library, so every generated schematic reports `lib_symbol_mismatch`. It is not
something the agents can fix, and feeding it back would burn every retry.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from codeagents.kicad.install import KicadInstall

BENIGN_CODES = {
    "lib_symbol_mismatch": (
        "SKiDL embeds its own copy of each symbol, which never byte-matches KiCad's library. Harmless: "
        "KiCad offers to update the symbols when you open the schematic."
    ),
    "footprint_link_issues": (
        "A footprint string doesn't resolve to a configured KiCad footprint library. This pipeline validates "
        "symbols, never footprints, so treat footprints as yours to confirm in KiCad - and power symbols "
        "don't need one at all."
    ),
}

# ERC codes that come up again and again, with the SKiDL change that clears
# them. The wording matters: a 7B model reads "Input Power pin not driven by
# any Output Power pins" several times without ever guessing "add a PWR_FLAG".
FIX_HINTS = {
    "power_pin_not_driven": (
        'add a PWR_FLAG to that net - `flag = Part("power", "PWR_FLAG")` then `that_net += flag[1]`. '
        "Every rail fed from a connector, a battery or a regulator input needs one, GND included."
    ),
    "pin_not_connected": "connect that pin to a net, or leave it out of the design.",
    "pin_not_driven": "that input isn't driven by anything: connect it to a rail or an output.",
}

# Violations that describe the drawing rather than the circuit. SKiDL places
# and routes the schematic itself, with a randomised algorithm that sometimes
# leaves a pin unrouted or two labels on one wire even though the netlist is
# right. When SKiDL's own (deterministic, circuit-level) ERC is clean, these
# are the drawing's fault and no rewrite of the circuit will change them.
DRAWING_ARTIFACT_CODES = frozenset(
    {
        "pin_not_connected",
        "pin_to_pin",
        "wire_dangling",
        "endpoint_off_grid",
        "label_multiple_wires",
        "different_unit_net",
        "global_label_dangling",
    }
)


@dataclass(frozen=True)
class Violation:
    code: str
    severity: str
    message: str
    where: str = ""

    @property
    def hint(self) -> str:
        return FIX_HINTS.get(self.code, "")

    def describe(self) -> str:
        location = f" at {self.where}" if self.where else ""
        hint = f" -- to fix: {self.hint}" if self.hint else ""
        return f"[{self.code}] {self.message}{location}{hint}"


@dataclass
class ErcResult:
    violations: list[Violation] = field(default_factory=list)  # real problems, errors first
    benign: list[Violation] = field(default_factory=list)  # known-harmless, reported but not retried
    report_path: Path | None = None
    failure: str | None = None  # kicad-cli itself couldn't run

    @property
    def errors(self) -> list[Violation]:
        return [v for v in self.violations if v.severity == "error"]

    @property
    def warnings(self) -> list[Violation]:
        return [v for v in self.violations if v.severity != "error"]

    @property
    def ok(self) -> bool:
        """True when nothing needs fixing (benign violations don't count)."""
        return self.failure is None and not self.violations

    def summary(self) -> str:
        if self.failure:
            return f"ERC could not run: {self.failure}"
        parts = [f"{len(self.errors)} error(s)", f"{len(self.warnings)} warning(s)"]
        if self.benign:
            parts.append(f"{len(self.benign)} benign")
        return ", ".join(parts)


def _walk_violations(payload: object) -> list[dict]:
    """Collect violation dicts from the ERC JSON, whose nesting has moved
    between KiCad releases (sheets -> violations, or a flat list).
    """
    found: list[dict] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "violations" and isinstance(value, list):
                found.extend(item for item in value if isinstance(item, dict))
            else:
                found.extend(_walk_violations(value))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_walk_violations(item))
    return found


def parse_erc_json(text: str) -> list[Violation]:
    try:
        payload = json.loads(text)
    except ValueError:
        return []
    violations: list[Violation] = []
    for raw in _walk_violations(payload):
        items = raw.get("items") or []
        where = ""
        if isinstance(items, list) and items and isinstance(items[0], dict):
            first = items[0]
            position = first.get("pos") or {}
            description = str(first.get("description", "")).strip()
            if isinstance(position, dict) and "x" in position:
                where = f"{description} ({position.get('x')}, {position.get('y')})".strip()
            else:
                where = description
        violations.append(
            Violation(
                code=str(raw.get("type") or raw.get("code") or "unknown"),
                severity=str(raw.get("severity", "error")).lower(),
                message=str(raw.get("description") or raw.get("message") or "").strip(),
                where=where,
            )
        )
    return violations


def run_erc(install: KicadInstall, schematic: Path, report_path: Path | None = None, timeout: float = 120) -> ErcResult:
    """Run `kicad-cli sch erc` and split the result into real and benign violations."""
    report = report_path or schematic.with_suffix(".erc.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(install.cli),
        "sch",
        "erc",
        "--format",
        "json",
        "--severity-all",
        "--output",
        str(report),
        str(schematic),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return ErcResult(failure=f"{type(exc).__name__}: {exc}")

    try:
        text = report.read_text(encoding="utf-8")
    except OSError:
        detail = (proc.stderr or proc.stdout or "").strip()
        return ErcResult(failure=f"no report produced (exit {proc.returncode}): {detail[:300]}")

    real: list[Violation] = []
    benign: list[Violation] = []
    for violation in parse_erc_json(text):
        (benign if violation.code in BENIGN_CODES else real).append(violation)
    real.sort(key=lambda v: 0 if v.severity == "error" else 1)
    return ErcResult(violations=real, benign=benign, report_path=report)
