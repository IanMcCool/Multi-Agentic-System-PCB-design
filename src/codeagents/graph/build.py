"""Assemble the codeagents LangGraph pipeline.

No checkpointer is attached by default: `.compile()` with no `checkpointer=`
keeps every run in-memory only, matching the tool's zero-side-effects
promise. `--session` support (an opt-in sqlite checkpointer under
`~/.codeagents/sessions/`) is layered on separately in cli.py.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from codeagents.cloud import Notice
from codeagents.config import Config
from codeagents.graph import nodes as node_factories
from codeagents.graph import routing
from codeagents.graph.nodes import LLMFactory, StreamSink, default_llm_factory
from codeagents.graph.state import CodeAgentState


def build_graph(
    config: Config,
    llm_factory: LLMFactory | None = None,
    sink: StreamSink | None = None,
    checkpointer=None,
    on_notice: Notice | None = None,
):
    factory = llm_factory or default_llm_factory(config, on_notice=on_notice)
    graph = StateGraph(CodeAgentState)

    graph.add_node("route", node_factories.make_route_node(config))
    graph.add_node("coder", node_factories.make_coder_node(config, factory, sink))
    graph.add_node("verify", node_factories.make_verify_node(config))
    graph.add_node("reviewer", node_factories.make_reviewer_node(config, factory, sink))
    graph.add_node("finalize", node_factories.make_finalize_node(config))

    graph.add_edge(START, "route")
    graph.add_edge("route", "coder")
    graph.add_edge("coder", "verify")

    graph.add_conditional_edges(
        "verify",
        routing.route_after_verify,
        {"reviewer": "reviewer", "coder": "coder", "finalize": "finalize"},
    )

    if config.explain:
        graph.add_node("explainer", node_factories.make_explainer_node(config, factory, sink))
        graph.add_edge("explainer", "finalize")
        review_map = {"accept": "explainer", "coder": "coder", "finalize": "finalize"}
    else:
        review_map = {"accept": "finalize", "coder": "coder", "finalize": "finalize"}

    graph.add_conditional_edges("reviewer", routing.route_after_review, review_map)

    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
