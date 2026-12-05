"""Tests for the PCB design pipeline.

The model, the SKiDL run and KiCad's ERC are all injected, so these exercise
the pipeline's decisions — when to retry, when to give up, when to ship a
design with warnings — without Ollama, KiCad or a subprocess.
"""

from __future__ import annotations

from pathlib import Path

from codeagents.graph.design import build_design_graph, initial_design_state, part_queries, search_queries
from codeagents.kicad.catalog import Catalog, Pin, Symbol
from codeagents.kicad.erc import ErcResult, Violation
from codeagents.kicad.install import KicadInstall
from codeagents.pcb.runner import RunResult, classify_outputs
from codeagents.settings import Settings
from tests.fakes import ScriptedModel

PLAN = "PARTS:\n- 330 ohm resistor\n- red LED\nNETS:\n- VCC to R to LED to GND\nNOTES:\n- 5V supply"
GOOD_CODE = '''```python
r1 = Part("Device", "R", value="330", footprint="Resistor_SMD:R_0805_2012Metric")
d1 = Part("Device", "LED", footprint="LED_SMD:LED_0805_2012Metric")
vcc, gnd = Net("VCC"), Net("GND")
vcc & r1 & d1 & gnd
```'''
BAD_SYMBOL_CODE = '```python\nr1 = Part("Device", "Resistor")\n```'


def _catalog() -> Catalog:
    return Catalog(
        "dir",
        [
            Symbol("Device", "R", "Resistor", "res", pins=(Pin("1", "~", "passive"), Pin("2", "~", "passive"))),
            Symbol("Device", "LED", "Light emitting diode", "led", pins=(Pin("1", "K", "passive"),)),
            Symbol("power", "PWR_FLAG", "Power flag", "flag"),
        ],
    )


def _install(tmp_path: Path) -> KicadInstall:
    return KicadInstall(cli=Path("kicad-cli"), symbol_dir=tmp_path, footprint_dir=None, major=9)


def _settings(**overrides) -> Settings:
    base = dict(
        planner_model="plan",
        coder_model="build",
        fixer_model="fix",
        reviewer_model="rev",
        design_review_enabled=False,
    )
    return Settings(**{**base, **overrides})


def _ok_run(schematic: Path, skidl_erc_clean: bool | None = True):
    def run(code, workdir, install, timeout=90):
        workdir.mkdir(parents=True, exist_ok=True)
        schematic.write_text("(kicad_sch)", encoding="utf-8")
        return RunResult(
            workdir=workdir, script_path=workdir / "design.py", schematic=schematic,
            netlist=workdir / "design.net", bom_xml=workdir / "design.xml",
            skidl_erc_clean=skidl_erc_clean,
        )

    return run


def _clean_erc(install, schematic, report=None, timeout=120):
    return ErcResult(violations=[], benign=[Violation("lib_symbol_mismatch", "warning", "mismatch")])


def _run_graph(
    model, tmp_path, *, runner=None, erc=_clean_erc, settings=None, max_iterations=3, request="an LED board"
):
    workdir = tmp_path / "design"
    schematic = workdir / "design.kicad_sch"
    graph = build_design_graph(
        settings or _settings(),
        _install(tmp_path),
        _catalog(),
        workdir,
        llm_factory=model.factory,
        runner=runner or _ok_run(schematic),
        erc=erc,
        export=False,
    )
    return graph.invoke(initial_design_state(request, max_iterations=max_iterations))


def test_part_queries_reads_the_plans_parts_section():
    assert part_queries(PLAN, "ignored") == ["330 ohm resistor", "red LED"]


def test_part_queries_falls_back_to_the_request_when_the_plan_has_no_sections():
    assert part_queries("just some prose", "an LED board\nwith a resistor") == ["an LED board", "with a resistor"]


def test_search_queries_drops_generic_staples():
    """Searching "220 ohm resistor" back returns noise the builder then copies."""
    plan = (
        "PARTS:\n"
        "- 220 Ohm resistor (for power LED)\n"
        "- 10uF 35V ceramic capacitor (input cap)\n"
        "- green power LED\n"
        "- 5V input header\n"
        "- AMS1117-3.3 LDO regulator\n"
        "- ESP32-S3-WROOM-1 module\n"
    )
    assert search_queries(plan, "") == ["AMS1117-3.3 LDO regulator", "ESP32-S3-WROOM-1 module"]


def test_search_queries_deduplicates():
    plan = "PARTS:\n- AMS1117-3.3 regulator\n- ams1117-3.3 regulator\n"
    assert search_queries(plan, "") == ["AMS1117-3.3 regulator"]


def test_happy_path_plans_builds_runs_and_ships(tmp_path):
    model = ScriptedModel(PLAN, GOOD_CODE)
    state = _run_graph(model, tmp_path)
    assert state["iteration"] == 1
    assert state["warning"] is None
    assert state["plan"] == PLAN
    assert 'Part("Device", "R"' in state["code"]
    assert state["artifacts"]["schematic"].endswith("design.kicad_sch")
    assert state["erc_benign"] == ["lib_symbol_mismatch: mismatch"]
    assert [str(spec) for spec in model.models_requested] == ["plan", "build"]


def test_the_builder_is_grounded_in_real_symbols(tmp_path):
    model = ScriptedModel(PLAN, GOOD_CODE)
    _run_graph(model, tmp_path)
    builder_prompt = model.last_prompt(1)
    assert "Device:R [pins: 1, 2]" in builder_prompt
    assert "PWR_FLAG" in builder_prompt  # the common-parts crib
    assert "do NOT" in builder_prompt.lower() or "Do NOT" in model.calls[1][0][1]


def test_an_invented_symbol_is_caught_before_running_and_fixed(tmp_path):
    model = ScriptedModel(PLAN, BAD_SYMBOL_CODE, GOOD_CODE)
    state = _run_graph(model, tmp_path)
    assert state["iteration"] == 2
    assert state["problems"] == []
    fix_prompt = model.last_prompt(2)
    assert "there is no symbol `Device:Resistor`" in fix_prompt
    assert "Device:R" in fix_prompt  # suggested the real one
    assert [str(spec) for spec in model.models_requested] == ["plan", "build", "fix"]


def test_a_script_that_fails_to_run_is_retried_with_the_error(tmp_path):
    calls: list[str] = []

    def flaky(code, workdir, install, timeout=90):
        calls.append(code)
        workdir.mkdir(parents=True, exist_ok=True)
        if len(calls) == 1:
            return RunResult(returncode=1, problems=["ERROR: Unable to find part X"], workdir=workdir)
        schematic = workdir / "design.kicad_sch"
        schematic.write_text("(kicad_sch)", encoding="utf-8")
        return RunResult(workdir=workdir, schematic=schematic)

    model = ScriptedModel(PLAN, GOOD_CODE, GOOD_CODE)
    state = _run_graph(model, tmp_path, runner=flaky)
    assert state["iteration"] == 2
    assert state["warning"] is None
    assert "Unable to find part X" in model.last_prompt(2)


def test_erc_violations_are_fed_back_then_the_design_ships_with_a_warning(tmp_path):
    def failing_erc(install, schematic, report=None, timeout=120):
        return ErcResult(violations=[Violation("power_pin_not_driven", "error", "Input Power pin not driven")])

    model = ScriptedModel(PLAN, GOOD_CODE, GOOD_CODE)
    state = _run_graph(model, tmp_path, erc=failing_erc, max_iterations=2)
    assert state["iteration"] == 2
    assert "power_pin_not_driven" in model.last_prompt(2)
    # Capped out, but the schematic is still delivered with an explanation.
    assert state["artifacts"]["schematic"]
    assert "unresolved ERC violation" in state["warning"]


def test_giving_up_on_a_script_that_never_runs_still_explains_itself(tmp_path):
    def always_fails(code, workdir, install, timeout=90):
        workdir.mkdir(parents=True, exist_ok=True)
        return RunResult(returncode=1, problems=["ERROR: boom"], workdir=workdir)

    model = ScriptedModel(PLAN, GOOD_CODE, GOOD_CODE)
    state = _run_graph(model, tmp_path, runner=always_fails, max_iterations=2)
    assert state["iteration"] == 2
    assert "Gave up after 2 attempt(s)" in state["warning"]
    assert "boom" in state["warning"]
    assert "schematic" not in state["artifacts"]


def test_the_reviewer_can_send_the_circuit_back(tmp_path):
    model = ScriptedModel(
        PLAN,
        GOOD_CODE,
        "VERDICT: revise\n- The LED has no series resistor",
        GOOD_CODE,
        "VERDICT: accept\n- Fine now",
    )
    state = _run_graph(model, tmp_path, settings=_settings(design_review_enabled=True))
    assert state["iteration"] == 2
    assert "no series resistor" in model.last_prompt(3)
    # Reviewed once; the second pass goes straight to running.
    assert [str(spec) for spec in model.models_requested] == ["plan", "build", "rev", "fix"]


def test_the_reviewer_accepting_proceeds_to_run(tmp_path):
    model = ScriptedModel(PLAN, GOOD_CODE, "VERDICT: accept\n- Looks right")
    state = _run_graph(model, tmp_path, settings=_settings(design_review_enabled=True))
    assert state["iteration"] == 1
    assert state["review_verdict"] == "accept"
    assert state["warning"] is None


def test_a_failed_schematic_placer_ships_the_netlist_without_retrying(tmp_path):
    """SKiDL's placer is randomised; the circuit can't be rewritten to fix it."""

    def netlist_only(code, workdir, install, timeout=90):
        workdir.mkdir(parents=True, exist_ok=True)
        netlist = workdir / "design.net"
        netlist.write_text("(export)", encoding="utf-8")
        return classify_outputs(RunResult(workdir=workdir, netlist=netlist), offset=5)

    model = ScriptedModel(PLAN, GOOD_CODE)
    state = _run_graph(model, tmp_path, runner=netlist_only)
    assert state["iteration"] == 1  # the agent was not asked again
    assert state["artifacts"]["netlist"].endswith("design.net")
    assert "schematic" not in state["artifacts"]
    assert "placer" in state["warning"]


def _drawing_artifact_erc(install, schematic, report=None, timeout=120):
    return ErcResult(violations=[Violation("pin_not_connected", "error", "Pin not connected")])


def test_a_drawing_artifact_is_not_retried_when_skidls_own_erc_was_clean(tmp_path):
    """SKiDL draws the schematic itself; an unrouted pin there isn't the circuit's fault."""
    model = ScriptedModel(PLAN, GOOD_CODE)
    state = _run_graph(model, tmp_path, erc=_drawing_artifact_erc)
    assert state["iteration"] == 1  # no pointless rewrite
    assert state["erc_real"] == []
    assert any("netlist is correct" in item for item in state["erc_benign"])


def test_the_same_violation_is_retried_when_the_circuit_itself_was_not_checked(tmp_path):
    """Without SKiDL's clean verdict, assume it's real and try to fix it."""
    schematic = tmp_path / "design" / "design.kicad_sch"
    model = ScriptedModel(PLAN, GOOD_CODE, GOOD_CODE)
    state = _run_graph(
        model,
        tmp_path,
        runner=_ok_run(schematic, skidl_erc_clean=None),
        erc=_drawing_artifact_erc,
        max_iterations=2,
    )
    assert state["iteration"] == 2
    assert "pin_not_connected" in model.last_prompt(2)


def test_erc_that_cannot_run_is_flagged_but_not_blamed_on_the_agent(tmp_path):
    def broken_erc(install, schematic, report=None, timeout=120):
        return ErcResult(failure="kicad-cli not found")

    model = ScriptedModel(PLAN, GOOD_CODE)
    state = _run_graph(model, tmp_path, erc=broken_erc)
    assert state["iteration"] == 1  # no pointless retries
    assert "ERC could not run" in state["warning"]
    assert state["artifacts"]["schematic"]
