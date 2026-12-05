"""Library page: search the local KiCad symbol libraries.

The same search the design pipeline uses to ground the agents, exposed so you
can check what's actually available (and what its pins are really called).
"""

from __future__ import annotations

import streamlit as st

from codeagents.graph.nodes import ollama_llm_factory, stream_chat
from codeagents.prompts.pcb import build_librarian_messages, describe_symbols
from codeagents.ui.widgets import (
    StreamBuffer,
    check_models,
    get_catalog,
    get_settings,
    notice_collector,
    rebuild_catalog,
    require_install,
    show_notices,
)


def render() -> None:
    settings = get_settings()
    st.title("Library")
    install = require_install(settings)
    if install is None:
        return
    catalog = get_catalog(settings)
    if catalog is None:
        return

    head, rebuild = st.columns([4, 1], vertical_alignment="bottom")
    head.caption(
        f"{len(catalog)} symbols from {len(catalog.libraries)} libraries in `{catalog.symbol_dir}`. "
        "This is what the design agents are allowed to use."
    )
    if rebuild.button("Rebuild index"):
        rebuild_catalog(settings)
        st.rerun()

    query = st.text_input("Search symbols", placeholder="usb-c receptacle, ams1117, esp32-s3 module, push button")
    if not query.strip():
        return

    results = catalog.search(query, limit=15)
    if not results:
        st.info("Nothing matched. Try fewer or more general words.")
        return

    st.caption(f"{len(results)} match(es)")
    for symbol in results:
        with st.expander(f"{symbol.ref} - {symbol.description or 'no description'}"):
            st.markdown(f"**Pins:** {symbol.pin_summary(60)}")
            if symbol.keywords:
                st.caption(f"Keywords: {symbol.keywords}")
            if symbol.fp_filters:
                st.caption(f"Footprint filters: {symbol.fp_filters}")
            st.code(f'Part("{symbol.lib}", "{symbol.name}", footprint="...")', language="python")

    if st.button("Ask the librarian about these"):
        if check_models(settings.librarian_model):
            notices, on_notice = notice_collector()
            factory = ollama_llm_factory(settings.ollama_base_url, settings.temperature, on_notice=on_notice)
            llm = factory(settings.spec_for("librarian_model"))
            messages = build_librarian_messages(query, describe_symbols(results[:8]))
            container = st.container()
            sink = StreamBuffer(container)
            try:
                stream_chat(llm, messages, sink)
            except Exception as exc:  # noqa: BLE001
                st.error(f"The librarian failed: {exc}")
            sink.flush()
            show_notices(notices)
