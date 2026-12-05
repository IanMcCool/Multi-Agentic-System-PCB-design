"""Tests for parsing and classifying KiCad ERC results."""

from __future__ import annotations

import json

from codeagents.kicad.erc import BENIGN_CODES, ErcResult, Violation, parse_erc_json, run_erc
from codeagents.kicad.install import KicadInstall

REPORT = {
    "$schema": "https://schemas.kicad.org/erc.v1.json",
    "source": "design.kicad_sch",
    "sheets": [
        {
            "path": "/",
            "violations": [
                {
                    "type": "power_pin_not_driven",
                    "severity": "error",
                    "description": "Input Power pin not driven by any Output Power pins",
                    "items": [{"description": "Symbol #PWR001 Pin 1", "pos": {"x": 148.59, "y": 113.03}}],
                },
                {
                    "type": "lib_symbol_mismatch",
                    "severity": "warning",
                    "description": "Symbol 'LED' doesn't match copy in library 'Device'",
                    "items": [{"description": "Symbol D1", "pos": {"x": 142.24, "y": 109.22}}],
                },
            ],
        }
    ],
}


def test_parses_type_severity_message_and_location():
    violations = parse_erc_json(json.dumps(REPORT))
    assert [v.code for v in violations] == ["power_pin_not_driven", "lib_symbol_mismatch"]
    first = violations[0]
    assert first.severity == "error"
    assert first.message.startswith("Input Power pin")
    assert "148.59" in first.where
    assert "#PWR001" in first.describe()


def test_parses_a_report_with_no_violations():
    assert parse_erc_json(json.dumps({"sheets": [{"path": "/", "violations": []}]})) == []


def test_invalid_json_is_not_fatal():
    assert parse_erc_json("not json at all") == []


def test_skidl_symbol_mismatch_is_treated_as_benign():
    assert "lib_symbol_mismatch" in BENIGN_CODES


def test_recurring_violations_carry_an_actionable_fix_hint():
    """"Input Power pin not driven" never suggests PWR_FLAG to a small model by itself."""
    violation = parse_erc_json(json.dumps(REPORT))[0]
    assert "PWR_FLAG" in violation.hint
    assert "PWR_FLAG" in violation.describe()


def test_a_violation_without_a_hint_still_describes_itself():
    violation = Violation("some_new_code", "warning", "something odd")
    assert violation.hint == ""
    assert violation.describe() == "[some_new_code] something odd"


def test_result_splits_errors_warnings_and_reports_cleanliness():
    real = [
        Violation("power_pin_not_driven", "error", "not driven"),
        Violation("unconnected_wire_endpoint", "warning", "dangling"),
    ]
    result = ErcResult(violations=real, benign=[Violation("lib_symbol_mismatch", "warning", "mismatch")])
    assert len(result.errors) == 1
    assert len(result.warnings) == 1
    assert not result.ok
    assert "1 error(s)" in result.summary()
    assert "1 benign" in result.summary()


def test_benign_only_counts_as_clean():
    result = ErcResult(violations=[], benign=[Violation("lib_symbol_mismatch", "warning", "mismatch")])
    assert result.ok


def test_missing_kicad_cli_is_reported_as_a_failure(tmp_path):
    install = KicadInstall(cli=tmp_path / "does-not-exist.exe", symbol_dir=tmp_path, footprint_dir=None, major=9)
    result = run_erc(install, tmp_path / "design.kicad_sch", tmp_path / "erc.json")
    assert not result.ok
    assert result.failure
    assert "ERC could not run" in result.summary()


def test_an_unrunnable_cli_is_reported_rather_than_called_clean(tmp_path):
    """A cli that exists but can't execute must not be mistaken for a clean run."""
    fake_cli = tmp_path / "kicad-cli.txt"
    fake_cli.write_text("not a program", encoding="utf-8")
    install = KicadInstall(cli=fake_cli, symbol_dir=tmp_path, footprint_dir=None, major=9)
    result = run_erc(install, tmp_path / "design.kicad_sch", tmp_path / "erc.json")
    assert not result.ok
    assert result.failure
