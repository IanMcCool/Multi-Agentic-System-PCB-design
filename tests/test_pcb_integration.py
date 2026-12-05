"""Checks that need the real KiCad and SKiDL. Skipped unless asked for.

    pytest -m integration

The important one here is that the worked example embedded in the builder's
prompt genuinely produces a schematic that passes KiCad's ERC. If that example
ever drifts out of date, every design starts from a bad demonstration.
"""

from __future__ import annotations

import pytest

from codeagents.graph.nodes import find_code_block
from codeagents.kicad.catalog import build_catalog
from codeagents.kicad.erc import DRAWING_ARTIFACT_CODES, run_erc
from codeagents.kicad.install import find_kicad
from codeagents.pcb.runner import extract_part_refs, run_skidl
from codeagents.pcb.safety import check_script
from codeagents.prompts.pcb import WORKED_EXAMPLE

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def install():
    found = find_kicad()
    if found is None:
        pytest.skip("KiCad isn't installed")
    return found


@pytest.fixture(scope="module")
def catalog(install):
    return build_catalog(install.symbol_dir)


def test_the_prompts_worked_example_passes_every_gate(install, catalog, tmp_path_factory):
    code = find_code_block(WORKED_EXAMPLE)
    assert code, "the builder prompt should contain a python example"

    # 1. the static screen
    assert check_script(code) == []

    # 2. every symbol it names really exists
    missing = [f"{ref.lib}:{ref.name}" for ref in extract_part_refs(code) if catalog.get(ref.lib, ref.name) is None]
    assert not missing, f"example uses symbols that don't exist: {missing}"

    # 3. SKiDL runs it, its own circuit-level ERC is clean, and files appear
    workdir = tmp_path_factory.mktemp("example")
    result = run_skidl(code, workdir, install, timeout=240)
    assert result.ok, result.problems
    assert result.skidl_erc_clean is True
    assert result.netlist is not None and result.netlist.stat().st_size > 0

    # 4. KiCad's ERC finds nothing the agent would be asked to fix. Artifacts of
    # SKiDL's randomised placer don't count: the netlist above is authoritative.
    blamed = [v.describe() for v in erc_of(install, result, workdir) if v.code not in DRAWING_ARTIFACT_CODES]
    assert blamed == []


def erc_of(install, result, workdir):
    return run_erc(install, result.schematic, workdir / "erc.json").violations


def test_a_stray_footprint_on_a_power_symbol_does_not_block_a_design(install, tmp_path_factory):
    """Models keep giving PWR_FLAG a footprint. It's a KiCad library-link
    warning, not an electrical fault, so it must not cost retries.
    """
    code = find_code_block(WORKED_EXAMPLE).replace(
        'Part("power", "PWR_FLAG")',
        'Part("power", "PWR_FLAG", footprint="Power_Symbol:Power_Symbol")',
    )
    assert 'footprint="Power_Symbol' in code

    workdir = tmp_path_factory.mktemp("power-footprint")
    result = run_skidl(code, workdir, install, timeout=240)
    assert result.ok, result.problems
    assert result.skidl_erc_clean is True  # the circuit itself is fine
    erc = run_erc(install, result.schematic, workdir / "erc.json")
    # Classified as harmless rather than sent back to the agent. Whether the
    # randomised placer also leaves a drawing artifact behind on this run is
    # not this test's business.
    assert any(v.code == "footprint_link_issues" for v in erc.benign)
    assert not any(v.code == "footprint_link_issues" for v in erc.violations)


def test_a_symbol_the_libraries_do_not_have_is_rejected_without_running(catalog):
    refs = extract_part_refs('j = Part("Connector", "Screw_Terminal_01x02_Invented")\n')
    assert catalog.get(refs[0].lib, refs[0].name) is None
    assert catalog.suggest(refs[0].lib, refs[0].name, 3)  # and we can suggest alternatives
