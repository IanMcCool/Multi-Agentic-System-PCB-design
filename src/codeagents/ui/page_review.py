"""Review page: run KiCad's ERC on any schematic and have it explained."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from codeagents.graph.nodes import ollama_llm_factory, stream_chat
from codeagents.kicad.erc import run_erc
from codeagents.prompts.pcb import build_erc_help_messages
from codeagents.ui.widgets import (
    StreamBuffer,
    check_models,
    describe_role_model,
    get_settings,
    notice_collector,
    require_install,
    show_notices,
)


def render() -> None:
    settings = get_settings()
    st.title("Review")
    st.caption(
        "Run KiCad's Electrical Rules Check on a schematic - one the agents made or one you drew yourself - "
        f"and have {describe_role_model(settings, 'librarian_model')} explain what the violations mean."
    )

    install = require_install(settings)
    if install is None:
        return

    last_design = (st.session_state.get("design_result") or {}).get("artifacts", {}).get("schematic", "")
    path_text = st.text_input(
        "Path to a .kicad_sch file",
        value=last_design,
        placeholder=r"C:\Users\...\Documents\kicad-designs\my-board\design.kicad_sch",
    )

    if st.button("Run ERC", type="primary"):
        schematic = Path(path_text.strip().strip('"'))
        if not path_text.strip() or not schematic.is_file():
            st.error(f"Not a file: {path_text!r}")
        elif schematic.suffix != ".kicad_sch":
            st.error("That isn't a schematic. Pick a `.kicad_sch` file.")
        else:
            with st.spinner("Running KiCad ERC..."):
                st.session_state.review_result = (str(schematic), run_erc(install, schematic))

    stored = st.session_state.get("review_result")
    if not stored:
        return
    schematic_path, result = stored
    st.caption(f"`{schematic_path}`")

    if result.failure:
        st.error(f"ERC couldn't run: {result.failure}")
        return
    if result.ok:
        st.success(f"No violations that need fixing ({result.summary()}).")
    else:
        st.warning(result.summary())

    for violation in result.violations:
        icon = ":material/error:" if violation.severity == "error" else ":material/warning:"
        st.markdown(f"{icon} **{violation.code}** - {violation.message}")
        if violation.where:
            st.caption(f"at {violation.where}")

    if result.benign:
        with st.expander(f"Ignored as harmless ({len(result.benign)})"):
            for violation in result.benign:
                st.caption(f"{violation.code}: {violation.message}")

    if result.violations and st.button("Explain these and suggest fixes"):
        if check_models(settings.librarian_model):
            notices, on_notice = notice_collector()
            factory = ollama_llm_factory(settings.ollama_base_url, settings.temperature, on_notice=on_notice)
            llm = factory(settings.spec_for("librarian_model"))
            messages = build_erc_help_messages(Path(schematic_path).name, [v.describe() for v in result.violations])
            container = st.container()
            sink = StreamBuffer(container)
            try:
                stream_chat(llm, messages, sink)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Couldn't explain the violations: {exc}")
            sink.flush()
            show_notices(notices)
