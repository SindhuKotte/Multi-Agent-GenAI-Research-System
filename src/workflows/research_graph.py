"""
LangGraph workflow definition.

Nodes:
  coordinator  →  researcher  →  analyst  →  reporter  →  reviewer
                                                            ↓
                                                     coordinator (loop)

Conditional edges route from the coordinator back into the pipeline when
the reviewer rejects the report, with a max-iteration safeguard.
"""

from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from src.agents.analyst import AnalysisAgent
from src.agents.coordinator import CoordinatorAgent
from src.agents.reporter import ReportAgent
from src.agents.researcher import ResearchAgent
from src.agents.reviewer import ReviewerAgent
from src.memory.state import ResearchState

logger = logging.getLogger(__name__)

# Singleton agent instances
_coordinator = CoordinatorAgent()
_researcher = ResearchAgent()
_analyst = AnalysisAgent()
_reporter = ReportAgent()
_reviewer = ReviewerAgent()


# ── Node wrappers ────────────────────────────────────────────────────────────

def coordinator_node(state: ResearchState) -> dict:
    return _coordinator.run(state)


def research_node(state: ResearchState) -> dict:
    return _researcher.run(state)


def analysis_node(state: ResearchState) -> dict:
    return _analyst.run(state)


def report_node(state: ResearchState) -> dict:
    return _reporter.run(state)


def review_node(state: ResearchState) -> dict:
    return _reviewer.run(state)


# ── Routing logic ────────────────────────────────────────────────────────────

def route_after_coordinator(state: ResearchState) -> str:
    """Decide where to go after the coordinator runs."""
    step = state.get("current_step", "research")
    status = state.get("status", "running")

    if status == "completed" or step == "done":
        return END

    return "researcher"


def route_after_reviewer(state: ResearchState) -> str:
    """After review, either finish or loop back through the coordinator."""
    if state.get("review_passed", False):
        return "coordinator_recheck"
    return "coordinator_recheck"


# ── Graph construction ───────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the research workflow graph."""
    graph = StateGraph(ResearchState)

    graph.add_node("coordinator", coordinator_node)
    graph.add_node("researcher", research_node)
    graph.add_node("analyst", analysis_node)
    graph.add_node("reporter", report_node)
    graph.add_node("reviewer", review_node)
    graph.add_node("coordinator_recheck", coordinator_node)

    graph.set_entry_point("coordinator")

    graph.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {"researcher": "researcher", END: END},
    )

    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "reporter")
    graph.add_edge("reporter", "reviewer")

    graph.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {"coordinator_recheck": "coordinator_recheck"},
    )

    graph.add_conditional_edges(
        "coordinator_recheck",
        route_after_coordinator,
        {"researcher": "researcher", END: END},
    )

    return graph.compile()


# Pre-compiled graph singleton
research_workflow = build_graph()
