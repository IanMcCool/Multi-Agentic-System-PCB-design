"""Tests for assembling and running the generated SKiDL script."""

from __future__ import annotations

import sys
from pathlib import Path

from codeagents.kicad.install import KicadInstall
from codeagents.pcb.runner import (
    SCHEMATIC_ATTEMPTS,
    SCHEMATIC_NAME,
    RunResult,
    assemble_script,
    classify_outputs,
    extract_part_refs,
    parse_skidl_erc,
    relabel_traceback,
    run_skidl,
    summarise_failure,
)


def _install(tmp_path: Path) -> KicadInstall:
    return KicadInstall(cli=Path("kicad-cli"), symbol_dir=tmp_path, footprint_dir=None, major=9)


def test_assembled_script_adds_imports_and_the_output_stage(tmp_path):
    script, offset = assemble_script('r = Part("Device", "R")', _install(tmp_path))
    assert "from skidl import *" in script
    assert "set_default_tool(KICAD9)" in script
    assert "generate_schematic()" in script
    assert "generate_netlist(file_=\"design.net\")" in script
    assert script.splitlines()[offset].startswith('r = Part')


def test_skidl_env_matches_the_kicad_major_version(tmp_path):
    assert _install(tmp_path).skidl_env() == {"KICAD9_SYMBOL_DIR": str(tmp_path)}


def test_extract_part_refs_handles_positional_keyword_and_mixed():
    code = (
        'a = Part("Device", "R")\n'
        'b = Part(lib="Device", name="LED")\n'
        'c = Part("power", name="PWR_FLAG")\n'
        'd = Net("VCC")\n'
    )
    refs = extract_part_refs(code)
    assert [(r.lib, r.name, r.line) for r in refs] == [
        ("Device", "R", 1),
        ("Device", "LED", 2),
        ("power", "PWR_FLAG", 3),
    ]


def test_extract_part_refs_ignores_non_literal_names():
    assert extract_part_refs('name = "R"\na = Part("Device", name)\n') == []


def test_extract_part_refs_on_unparseable_code():
    assert extract_part_refs("a = Part(") == []


def test_relabel_traceback_shifts_line_numbers_onto_the_agents_code():
    raw = 'File "C:\\tmp\\design.py", line 9, in <module>\nValueError: boom'
    assert 'File "your code", line 4' in relabel_traceback(raw, offset=5)


def test_relabel_traceback_leaves_preamble_lines_alone():
    raw = 'File "design.py", line 2, in <module>'
    assert relabel_traceback(raw, offset=5) == raw


def test_summarise_failure_prefers_skidl_error_lines():
    result = RunResult(returncode=1, stdout="ERROR: Unable to find part NoSuch in library Device.\nnoise")
    assert summarise_failure(result, 5) == ["ERROR: Unable to find part NoSuch in library Device."]


def test_summarise_failure_explains_a_timeout():
    assert "in time" in summarise_failure(RunResult(timed_out=True), 5)[0]


def test_failing_script_reports_the_error_and_no_schematic(tmp_path):
    """Runs for real: the script raises before the output stage, so nothing is produced."""
    result = run_skidl('raise ValueError("boom")', tmp_path / "run", _install(tmp_path), timeout=120,
                       python=sys.executable)
    assert not result.ok
    assert result.schematic is None
    assert any("boom" in problem for problem in result.problems)
    assert (tmp_path / "run" / "design.py").is_file()


def test_the_output_stage_retries_the_randomised_schematic_placer(tmp_path):
    script, _ = assemble_script("pass", _install(tmp_path))
    assert f"for _attempt in range({SCHEMATIC_ATTEMPTS})" in script
    assert SCHEMATIC_ATTEMPTS > 1


def test_a_missing_schematic_with_a_netlist_is_not_the_agents_fault(tmp_path):
    """SKiDL's placer fails at random; sending the circuit back can't help."""
    result = classify_outputs(RunResult(netlist=tmp_path / "design.net"), offset=5)
    assert result.problems == []
    assert result.note and "placer" in result.note


def test_producing_nothing_at_all_is_the_scripts_fault():
    result = classify_outputs(RunResult(returncode=1, stdout="ERROR: Unable to find part X"), offset=5)
    assert result.note is None
    assert result.problems


def test_parse_skidl_erc_reads_its_own_verdict():
    assert parse_skidl_erc("ERC INFO: No errors or warnings found while running ERC.") is True
    assert parse_skidl_erc("2 errors found while running ERC.\n0 warnings found while running ERC.") is False
    assert parse_skidl_erc("0 errors found while running ERC.\n0 warnings found while running ERC.") is True
    assert parse_skidl_erc("nothing relevant here") is None


def test_a_run_records_whether_skidls_own_erc_was_clean(tmp_path):
    result = classify_outputs(
        RunResult(
            schematic=tmp_path / "design.kicad_sch",
            stdout="ERC INFO: No errors or warnings found while running ERC.",
        ),
        offset=5,
    )
    assert result.skidl_erc_clean is True


def test_a_complete_run_has_no_note(tmp_path):
    result = classify_outputs(
        RunResult(schematic=tmp_path / "design.kicad_sch", netlist=tmp_path / "design.net"), offset=5
    )
    assert result.ok
    assert result.note is None


def test_a_stale_schematic_is_cleared_before_running(tmp_path):
    """A failed attempt must not pass off the previous attempt's schematic."""
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / SCHEMATIC_NAME).write_text("(kicad_sch stale)", encoding="utf-8")
    result = run_skidl('raise ValueError("boom")', workdir, _install(tmp_path), timeout=120,
                       python=sys.executable)
    assert result.schematic is None
    assert not (workdir / SCHEMATIC_NAME).exists()
