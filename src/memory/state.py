"""
Shared state that flows through the LangGraph workflow.

ResearchState is the TypedDict used as the graph state — every node reads from
and writes to this single object.  SharedMemory is a convenience wrapper for
programmatic access outside the graph (e.g. FastAPI handlers).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


def _merge_lists(left: list, right: list) -> list:
    """Reducer that appends new items to an existing list."""
    return left + right


def _replace(left: Any, right: Any) -> Any:
    """Reducer that simply replaces the old value."""
    return right


class ResearchState(TypedDict, total=False):
    """
    Central state schema for the LangGraph workflow.

    Every field uses an annotated reducer so that parallel node updates
    are merged deterministically.
    """

    # Original user query
    query: Annotated[str, _replace]

    # Coordinator's task decomposition
    subtasks: Annotated[list[str], _replace]
    current_step: Annotated[str, _replace]

    # Research agent outputs
    research_notes: Annotated[list[str], _merge_lists]
    source_documents: Annotated[list[dict], _merge_lists]

    # Analysis agent outputs
    analysis_insights: Annotated[list[str], _merge_lists]
    statistics: Annotated[dict, _replace]

    # Report agent output
    report_markdown: Annotated[str, _replace]

    # Reviewer feedback
    review_feedback: Annotated[str, _replace]
    review_passed: Annotated[bool, _replace]

    # Workflow control
    iteration: Annotated[int, _replace]
    max_iterations: Annotated[int, _replace]
    status: Annotated[str, _replace]  # running | completed | failed
    errors: Annotated[list[str], _merge_lists]
    logs: Annotated[list[str], _merge_lists]

    # LangGraph message history (used by agent nodes that call LLMs)
    messages: Annotated[list, add_messages]


@dataclass
class SharedMemory:
    """
    Convenience wrapper around ResearchState for use outside the graph
    (e.g. API layer, tests).  Provides helper methods to read/write sections
    of state and to produce an initial blank state.
    """

    state: dict = field(default_factory=dict)

    @classmethod
    def create(cls, query: str, max_iterations: int = 5) -> "SharedMemory":
        initial: ResearchState = {
            "query": query,
            "subtasks": [],
            "current_step": "coordinator",
            "research_notes": [],
            "source_documents": [],
            "analysis_insights": [],
            "statistics": {},
            "report_markdown": "",
            "review_feedback": "",
            "review_passed": False,
            "iteration": 0,
            "max_iterations": max_iterations,
            "status": "running",
            "errors": [],
            "logs": [f"[{_ts()}] Workflow initialised for query: {query}"],
            "messages": [],
        }
        return cls(state=initial)

    def log(self, message: str) -> None:
        self.state.setdefault("logs", []).append(f"[{_ts()}] {message}")

    def add_research_note(self, note: str) -> None:
        self.state.setdefault("research_notes", []).append(note)

    def add_analysis_insight(self, insight: str) -> None:
        self.state.setdefault("analysis_insights", []).append(insight)

    def set_report(self, markdown: str) -> None:
        self.state["report_markdown"] = markdown

    def to_dict(self) -> dict:
        return dict(self.state)


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
