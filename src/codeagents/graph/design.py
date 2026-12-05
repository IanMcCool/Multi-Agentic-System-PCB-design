"""The PCB design pipeline: a description in, a checked KiCad project out.

    START -> plan -> parts -> build -> checks -> [review] -> run -> erc -> export -> END
                               ^                   |          |      |
                               +-- fix ------------+----------+------+

Three of those stages involve no model at all, and they're what makes the
thing trustworthy with 7B-class models:

* `checks`  - the script is parsed, screened against an allowlist, and every
  `Part("Lib","Symbol")` is looked up in the real libraries before it runs.
* `run`     - SKiDL executes in an isolated process and must actually produce
  a schematic.
* `erc`     - KiCad's own Electrical Rules Check passes judgement.

Anything they report goes back to the fixing agent, up to `max_iterations`.
A design that still has ERC violations is delivered anyway, with a warning:
a schematic you can open and correct beats nothing.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from codeagents.cloud import Notice, running_model
from codeagents.graph.nodes import (
    LLMFactory,
    StreamSink,
    find_code_block,
    ollama_llm_factory,
    parse_review,
    stream_chat,
)
from codeagents.kicad.catalog import Catalog, Symbol
from codeagents.kicad.erc import DRAWING_ARTIFACT_CODES, ErcResult, run_erc
from codeagents.kicad.export import export_bom_csv, export_pdf, export_svg
from codeagents.kicad.install import KicadInstall
from codeagents.pcb.checks import check_pin_references
from codeagents.pcb.runner import RunResult, extract_part_refs, run_skidl
from codeagents.pcb.safety import check_script
from codeagents.prompts import pcb
from codeagents.settings import Settings

MAX_SYMBOLS_IN_PROMPT = 36
MAX_PART_QUERIES = 10
HITS_PER_QUERY = 2

# Words that describe a staple rather than a specific part. A line like
# "220 ohm resistor (for the power LED)" needs no library search: Device:R is
# already in the prompt with its pins, while searching that text back returns
# transistor arrays and optocouplers that the builder then tries to use.
GENERIC_WORDS = frozenset(
    """
    resistor resistors capacitor capacitors cap caps ceramic electrolytic polarized tantalum
    led leds diode diodes crystal switch button push header headers pin pins socket terminal
    screw block connector ground gnd power supply input output in out decoupling bypass bulk
    series parallel current limiting voltage green red blue yellow white amber ohm ohms
    for the and with a an of to on from rail rails net nets test point jumper value optional
    """.split()
)
# "10uF", "3.3v", "220", "16mhz" and friends.
_VALUE_LIKE = re.compile(r"^[\d.]+(k|m|u|n|p|r|v|a|w|hz|khz|mhz|ghz|uf|nf|pf|mah|ah|ma|ohm)?$")


class DesignState(TypedDict):
    request: str
    plan: str
    symbols_context: str
    code: str | None
    problems: list[str]
    stage: str  # which gate last complained: "checks" | "run" | "erc" | ""
    review_verdict: str | None
    review_feedback: str | None
    reviewed: bool
    erc_summary: str
    erc_real: list[str]
    erc_benign: list[str]
    artifacts: dict[str, str]
    run_note: str | None  # something that went wrong but isn't the circuit's fault
    skidl_erc_clean: bool | None  # SKiDL's own check on the circuit, not the drawing
    iteration: int
    max_iterations: int
    warning: str | None


def initial_design_state(request: str, *, max_iterations: int = 3) -> DesignState:
    return DesignState(
        request=request,
        plan="",
        symbols_context="",
        code=None,
        problems=[],
        stage="",
        review_verdict=None,
        review_feedback=None,
        reviewed=False,
        erc_summary="",
        erc_real=[],
        erc_benign=[],
        artifacts={},
        run_note=None,
        skidl_erc_clean=None,
        iteration=0,
        max_iterations=max_iterations,
        warning=None,
    )


_SECTION = re.compile(r"^\s*(PARTS|NETS|NOTES)\s*:", re.IGNORECASE)


def part_queries(plan: str, request: str) -> list[str]:
    """Search terms for the library, taken from the plan's PARTS section.

    Falls back to the request itself if the planner ignored the format, which
    small models sometimes do.
    """
    queries: list[str] = []
    in_parts = False
    for line in plan.splitlines():
        header = _SECTION.match(line)
        if header:
            in_parts = header.group(1).upper() == "PARTS"
            continue
        if in_parts:
            item = line.strip().lstrip("-*").strip()
            if item:
                queries.append(item)
    if not queries:
        queries = [line.strip() for line in request.splitlines() if line.strip()]
    return queries[:MAX_PART_QUERIES]


def search_queries(plan: str, request: str) -> list[str]:
    """The part descriptions actually worth searching the libraries for.

    Duplicates and purely generic lines are dropped, because every generic
    staple is already in the prompt with its real pin names and a search for
    one only adds noise for the builder to copy.
    """
    queries: list[str] = []
    seen: set[str] = set()
    for raw in part_queries(plan, request):
        cleaned = raw.strip()
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        words = [word for word in re.split(r"[^\w.+-]+", key) if word]
        specific = [w for w in words if w not in GENERIC_WORDS and not _VALUE_LIKE.match(w)]
        if specific:
            queries.append(cleaned)
    return queries


def build_design_graph(
    settings: Settings,
    install: KicadInstall,
    catalog: Catalog,
    workdir: Path,
    *,
    llm_factory: LLMFactory | None = None,
    sink: StreamSink | None = None,
    on_notice: Notice | None = None,
    runner: Callable[..., RunResult] = run_skidl,
    erc: Callable[..., ErcResult] = run_erc,
    export: bool = True,
):
    factory = llm_factory or ollama_llm_factory(
        settings.ollama_base_url, settings.temperature, on_notice=on_notice
    )

    def plan_node(state: DesignState) -> DesignState:
        spec = settings.spec_for("planner_model")
        llm = factory(spec)
        label = f"Design planner ({running_model(llm, spec)})"
        plan = stream_chat(llm, pcb.build_planner_messages(state["request"]), sink, label=label)
        return {**state, "plan": plan.strip()}

    def parts_node(state: DesignState) -> DesignState:
        """No model here: search the real libraries for each planned part so the
        builder can only choose symbols that exist.
        """
        found: list[Symbol] = []
        seen: set[str] = set()
        # The staples go in first: they're what a generic description ("a 10uF
        # ceramic capacitor") never finds by keyword, and what a model invents
        # a footprint-library name for when it isn't shown the real one.
        for lib, name in pcb.STAPLE_SYMBOLS:
            staple = catalog.get(lib, name)
            if staple is not None and staple.ref not in seen:
                seen.add(staple.ref)
                found.append(staple)
        for query in search_queries(state["plan"], state["request"]):
            for symbol in catalog.search(query, limit=HITS_PER_QUERY):
                if symbol.ref not in seen:
                    seen.add(symbol.ref)
                    found.append(symbol)
        context = pcb.describe_symbols(found[:MAX_SYMBOLS_IN_PROMPT])
        return {**state, "symbols_context": context or "(nothing matched; rely on the common parts below)"}

    def build_node(state: DesignState) -> DesignState:
        first_attempt = state["iteration"] == 0
        role = "coder_model" if first_attempt else "fixer_model"
        spec = settings.spec_for(role)
        llm = factory(spec)
        who = "Circuit builder" if first_attempt else "Fixer"
        label = f"{who} ({running_model(llm, spec)}), attempt {state['iteration'] + 1}"
        messages = pcb.build_builder_messages(
            state["request"],
            state["plan"],
            state["symbols_context"],
            problems=state["problems"] or None,
            previous_code=state["code"],
            review_feedback=state["review_feedback"] if state["review_verdict"] == "revise" else None,
        )
        output = stream_chat(llm, messages, sink, label=label)
        return {
            **state,
            "code": find_code_block(output) or output.strip(),
            "iteration": state["iteration"] + 1,
            "problems": [],
            "stage": "",
            "review_verdict": None,
            "review_feedback": None,
        }

    def checks_node(state: DesignState) -> DesignState:
        code = state["code"] or ""
        problems = check_script(code)
        if not problems:  # only worth checking symbols once the script parses
            for ref in extract_part_refs(code):
                if catalog.get(ref.lib, ref.name) is None:
                    suggestions = ", ".join(catalog.suggest(ref.lib, ref.name, 4))
                    problems.append(
                        f"line {ref.line}: there is no symbol `{ref.lib}:{ref.name}`. "
                        f"Closest real ones: {suggestions}"
                    )
        # Pins only once the symbols are all real. A footprint on a power
        # symbol isn't checked here: the output stage strips those, which is
        # quicker than persuading a model to stop adding them.
        if not problems:
            problems = check_pin_references(code, catalog)
        return {**state, "problems": problems, "stage": "checks" if problems else ""}

    def review_node(state: DesignState) -> DesignState:
        spec = settings.spec_for("reviewer_model")
        llm = factory(spec)
        label = f"Design reviewer ({running_model(llm, spec)})"
        messages = pcb.build_reviewer_messages(state["request"], state["plan"], state["code"] or "")
        verdict, feedback = parse_review(stream_chat(llm, messages, sink, label=label))
        return {**state, "review_verdict": verdict, "review_feedback": feedback, "reviewed": True}

    def run_node(state: DesignState) -> DesignState:
        result = runner(state["code"] or "", workdir, install, timeout=settings.run_timeout)
        artifacts = dict(state["artifacts"])
        for key, path in (
            ("script", result.script_path),
            ("schematic", result.schematic),
            ("netlist", result.netlist),
            ("bom_xml", result.bom_xml),
        ):
            if path is not None:
                artifacts[key] = str(path)
            else:
                artifacts.pop(key, None)
        return {
            **state,
            "problems": list(result.problems),
            "stage": "run" if result.problems else "",
            "artifacts": artifacts,
            "run_note": result.note,
            "skidl_erc_clean": result.skidl_erc_clean,
        }

    def erc_node(state: DesignState) -> DesignState:
        schematic = Path(state["artifacts"]["schematic"])
        result = erc(install, schematic, workdir / "erc.json")
        artifacts = dict(state["artifacts"])
        if result.report_path is not None:
            artifacts["erc_report"] = str(result.report_path)

        # If SKiDL's own circuit-level ERC was clean, complaints about the
        # drawing are the placer's doing and no rewrite will fix them.
        drawing_only = state["run_note"] is None and state.get("skidl_erc_clean") is True
        fixable = [v for v in result.violations if not (drawing_only and v.code in DRAWING_ARTIFACT_CODES)]
        artifacts_of_drawing = [v for v in result.violations if v not in fixable]

        real = [v.describe() for v in fixable]
        benign = [f"{v.code}: {v.message}" for v in result.benign]
        benign += [f"{v.code}: {v.message} (SKiDL drew this; the netlist is correct)" for v in artifacts_of_drawing]
        # A broken kicad-cli is our problem, not something the agent can fix.
        problems = [f"KiCad ERC: {item}" for item in real] if real else []
        return {
            **state,
            "erc_summary": result.summary(),
            "erc_real": real,
            "erc_benign": benign,
            "problems": problems,
            "stage": "erc" if problems else "",
            "artifacts": artifacts,
        }

    def export_node(state: DesignState) -> DesignState:
        artifacts = dict(state["artifacts"])
        schematic = Path(artifacts["schematic"])
        if export:
            svg, _ = export_svg(install, schematic, workdir / "preview")
            if svg is not None:
                artifacts["preview_svg"] = str(svg)
            pdf, _ = export_pdf(install, schematic, workdir / "design.pdf")
            if pdf is not None:
                artifacts["pdf"] = str(pdf)
            bom, _ = export_bom_csv(install, schematic, workdir / "design-bom.csv")
            if bom is not None:
                artifacts["bom_csv"] = str(bom)
        return {**state, "artifacts": artifacts}

    def finalize_node(state: DesignState) -> DesignState:
        warning: str | None = None
        attempts = state["iteration"]
        if state["stage"] == "erc" and state["problems"]:
            warning = (
                f"Delivered with {len(state['erc_real'])} unresolved ERC violation(s) after {attempts} "
                "attempt(s). The schematic opens in KiCad; fix the rest there."
            )
        elif state["problems"]:
            listed = "; ".join(state["problems"][:3])
            warning = f"Gave up after {attempts} attempt(s) at the {state['stage'] or 'build'} stage: {listed}"
        elif state["run_note"]:
            warning = state["run_note"]
        elif state["erc_summary"].startswith("ERC could not run"):
            warning = state["erc_summary"]
        return {**state, "warning": warning}

    def after_checks(state: DesignState) -> str:
        if state["problems"]:
            return "build" if state["iteration"] < state["max_iterations"] else "finalize"
        if settings.design_review_enabled and not state["reviewed"]:
            return "review"
        return "run"

    def after_review(state: DesignState) -> str:
        if state["review_verdict"] == "revise" and state["iteration"] < state["max_iterations"]:
            return "build"
        return "run"

    def after_run(state: DesignState) -> str:
        if state["problems"]:
            return "build" if state["iteration"] < state["max_iterations"] else "finalize"
        if "schematic" not in state["artifacts"]:
            # SKiDL's placer gave up. There's nothing for ERC to read and
            # nothing the agent could rewrite to help, so ship the netlist.
            return "finalize"
        return "erc"

    def after_erc(state: DesignState) -> str:
        if state["problems"] and state["iteration"] < state["max_iterations"]:
            return "build"
        return "export"  # deliver it either way; finalize explains what's left

    graph = StateGraph(DesignState)
    graph.add_node("plan", plan_node)
    graph.add_node("parts", parts_node)
    graph.add_node("build", build_node)
    graph.add_node("checks", checks_node)
    graph.add_node("review", review_node)
    graph.add_node("run", run_node)
    graph.add_node("erc", erc_node)
    graph.add_node("export", export_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "parts")
    graph.add_edge("parts", "build")
    graph.add_edge("build", "checks")
    graph.add_conditional_edges(
        "checks", after_checks, {"build": "build", "review": "review", "run": "run", "finalize": "finalize"}
    )
    graph.add_conditional_edges("review", after_review, {"build": "build", "run": "run"})
    graph.add_conditional_edges(
        "run", after_run, {"build": "build", "erc": "erc", "finalize": "finalize"}
    )
    graph.add_conditional_edges("erc", after_erc, {"build": "build", "export": "export"})
    graph.add_edge("export", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
