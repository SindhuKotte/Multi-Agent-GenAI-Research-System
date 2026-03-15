"""
Integration test for the full LangGraph workflow using fake LLMs.

Patches all agents to use a FakeListChatModel so the graph can run
end-to-end without API keys.
"""

import json
from unittest.mock import patch

import pytest
from langchain_community.chat_models import FakeListChatModel

from src.memory.state import ResearchState
from src.workflows.research_graph import build_graph


def _make_fake_llm():
    """Build a fake LLM that returns canned JSON for each agent stage."""
    coordinator_resp = json.dumps({
        "interpreted_query": "Test topic analysis",
        "subtasks": ["Research the topic: test"],
        "execution_order": "sequential",
    })
    researcher_resp = json.dumps({
        "research_notes": ["Finding 1", "Finding 2"],
        "confidence": "medium",
        "gaps": [],
    })
    analyst_resp = json.dumps({
        "insights": [
            {"category": "trend", "title": "Trend A", "detail": "Trending up"}
        ],
        "statistics": {"total_findings": "2"},
        "summary": "Two key findings identified.",
    })
    reporter_resp = (
        "# Research Report: Test Topic\n\n"
        "## Executive Summary\nSummary here.\n\n"
        "## Key Insights\n- Insight 1\n\n"
        "## Comparative Analysis\nN/A\n\n"
        "## Risks & Recommendations\n- Risk 1\n\n"
        "## Conclusion\nDone."
    )
    reviewer_resp = json.dumps({
        "passed": True,
        "score": 8,
        "section_feedback": {},
        "issues": [],
        "suggestions": [],
    })
    # coordinator_recheck sees review_passed=True → returns "done"
    coordinator_recheck = json.dumps({
        "interpreted_query": "done",
        "subtasks": [],
        "execution_order": "sequential",
    })

    return FakeListChatModel(responses=[
        coordinator_resp,
        researcher_resp,
        analyst_resp,
        reporter_resp,
        reviewer_resp,
        coordinator_recheck,
    ])


@pytest.fixture
def initial_state() -> ResearchState:
    return {
        "query": "Test multi-agent workflow",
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
        "max_iterations": 3,
        "status": "running",
        "errors": [],
        "logs": [],
        "messages": [],
    }


@patch("src.tools.llm_factory.get_llm")
@patch("src.agents.researcher.retrieve", return_value=[])
@patch("src.agents.researcher.format_retrieved_context", return_value="(no docs)")
def test_full_workflow(mock_ctx, mock_retrieve, mock_get_llm, initial_state):
    """The graph should run to completion and produce a report."""
    fake = _make_fake_llm()
    mock_get_llm.return_value = fake

    graph = build_graph()
    final = graph.invoke(initial_state)

    assert final["status"] == "completed"
    assert final["report_markdown"] != ""
    assert len(final["logs"]) > 0
