"""Design page: describe a board, get a KiCad schematic that passed ERC."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from codeagents.graph.design import DesignState, build_design_graph, initial_design_state
from codeagents.ui.widgets import (
    StreamBuffer,
    check_models,
    describe_role_model,
    get_catalog,
    get_settings,
    notice_collector,
    require_install,
    show_notices,
)

EXAMPLE = (
    "A small breakout board: USB-C connector for 5V in, an AMS1117-3.3 regulator with input and output "
    "capacitors, a power LED with a series resistor, a reset push button, and a 1x08 pin header for GPIO."
)


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())[:5]
    return "-".join(words) or "design"


def _preview(svg_path: Path) -> None:
    try:
        svg = svg_path.read_text(encoding="utf-8")
    except OSError as exc:
        st.caption(f"Couldn't read the preview: {exc}")
        return
    # The export has no background of its own and draws in dark ink, so give
    # it white backing rather than letting a dark theme swallow it.
    components.html(
        f'<div style="background:#fff;padding:8px;overflow:auto">{svg}</div>', height=560, scrolling=True
    )


def _download(label: str, path_text: str | None, mime: str) -> None:
    if not path_text:
        return
    path = Path(path_text)
    try:
        data = path.read_bytes()
    except OSError:
        return
    st.download_button(label, data, file_name=path.name, mime=mime, key=f"dl-{path.name}")


def _show_result(state: DesignState) -> None:
    artifacts = state.get("artifacts", {})
    if state.get("warning"):
        st.warning(state["warning"])
    elif artifacts.get("schematic"):
        st.success(f"Schematic generated and checked by KiCad ERC: {state['erc_summary']}.")

    preview, files, script, plan, erc = st.tabs(["Schematic", "Files", "SKiDL script", "Plan", "ERC"])

    with preview:
        if artifacts.get("preview_svg"):
            _preview(Path(artifacts["preview_svg"]))
        else:
            st.caption("No preview was produced.")

    with files:
        folder = Path(artifacts.get("schematic", "")).parent if artifacts.get("schematic") else None
        if folder:
            st.caption("Everything was written here; open the schematic in KiCad:")
            st.code(str(folder), language=None)
        columns = st.columns(2)
        with columns[0]:
            _download("Schematic (.kicad_sch)", artifacts.get("schematic"), "text/plain")
            _download("Netlist (.net)", artifacts.get("netlist"), "text/plain")
            _download("BOM (.csv)", artifacts.get("bom_csv"), "text/csv")
        with columns[1]:
            _download("Schematic PDF", artifacts.get("pdf"), "application/pdf")
            _download("BOM (.xml)", artifacts.get("bom_xml"), "application/xml")
            _download("SKiDL script (.py)", artifacts.get("script"), "text/x-python")

    with script:
        st.caption("The circuit the builder agent wrote. Imports and the output calls are added around it.")
        st.code(state.get("code") or "", language="python")

    with plan:
        st.markdown(state.get("plan") or "_No plan was produced._")

    with erc:
        st.caption(state.get("erc_summary") or "ERC did not run.")
        if state.get("erc_real"):
            st.markdown("**Unresolved violations**")
            for item in state["erc_real"]:
                st.markdown(f"- {item}")
        if state.get("erc_benign"):
            with st.expander(f"Ignored as harmless ({len(state['erc_benign'])})"):
                for item in state["erc_benign"]:
                    st.caption(item)


def render() -> None:
    settings = get_settings()
    st.title("Design")
    st.caption(
        f"Planner {describe_role_model(settings, 'planner_model')} -> builder "
        f"{describe_role_model(settings, 'coder_model')} -> KiCad's own ERC -> fixer "
        f"{describe_role_model(settings, 'fixer_model')}. Output: a schematic, netlist and BOM."
    )

    install = require_install(settings)
    if install is None:
        return
    catalog = get_catalog(settings)
    if catalog is None or not len(catalog):
        st.error("The symbol library index is empty. Rebuild it on the Library page.")
        return
    st.caption(
        f"KiCad {install.major} at `{install.cli}` - {len(catalog)} symbols indexed from "
        f"{len(catalog.libraries)} libraries."
    )

    request = st.text_area("Describe the board", height=140, placeholder=EXAMPLE)
    name_col, review_col = st.columns([2, 2], vertical_alignment="bottom")
    project = name_col.text_input("Project name (optional)", placeholder="usb-breakout")
    review = review_col.checkbox(
        "Review the circuit before building",
        value=settings.design_review_enabled,
        help=f"An extra pass by {describe_role_model(settings, 'reviewer_model')} to catch missing decoupling, "
        "unlimited LEDs and similar. Slower, because the models swap in and out of the GPU.",
    )

    if st.button("Design it", type="primary"):
        if not request.strip():
            st.warning("Describe the board first.")
            return
        models = [settings.planner_model, settings.coder_model, settings.fixer_model]
        if review:
            models.append(settings.reviewer_model)
        if not check_models(*models):
            return

        run_settings = replace(settings, design_review_enabled=review)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        workdir = settings.designs_dir() / f"{_slug(project or request)}-{stamp}"
        notices, on_notice = notice_collector()
        error: Exception | None = None
        with st.status("Agents working...", expanded=True) as status:
            sink = StreamBuffer(status)
            try:
                graph = build_design_graph(
                    run_settings, install, catalog, workdir, sink=sink, on_notice=on_notice
                )
                result = graph.invoke(initial_design_state(request, max_iterations=settings.max_iterations))
            except Exception as exc:  # noqa: BLE001 - shown to the user below
                error = exc
            sink.flush()
            if error is None:
                status.update(
                    label=f"Done after {result['iteration']} attempt(s)", state="complete", expanded=False
                )
            else:
                status.update(label="Failed", state="error")
        show_notices(notices)
        if error is not None:
            st.error(f"The design run failed: {error}")
        else:
            try:  # keep the prompt next to its output, for provenance
                (workdir / "request.txt").write_text(request, encoding="utf-8")
            except OSError:
                pass
            st.session_state.design_result = result

    if last := st.session_state.get("design_result"):
        _show_result(last)
