"""Tests for individual agents using a fake LLM."""

import json

import pytest
from langchain_community.chat_models import FakeListChatModel

from src.agents.coordinator import CoordinatorAgent
from src.agents.analyst import AnalysisAgent
from src.agents.reporter import ReportAgent
from src.agents.reviewer import ReviewerAgent
from src.memory.state import ResearchState


def _fake_llm(responses: list[str]) -> FakeListChatModel:
    return FakeListChatModel(responses=responses)


def _base_state(**overrides) -> ResearchState:
    state: ResearchState = {
        "query": "Test topic",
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
        "max_iterations": 5,
        "status": "running",
        "errors": [],
        "logs": [],
        "messages": [],
    }
    state.update(overrides)
    return state


class TestCoordinatorAgent:
    def test_first_iteration_decomposes_query(self):
        response = json.dumps({
            "interpreted_query": "Testing coordinator",
            "subtasks": ["Research X", "Analyze Y", "Report Z"],
            "execution_order": "sequential",
        })
        agent = CoordinatorAgent(llm=_fake_llm([response]))
        result = agent.run(_base_state())

        assert result["current_step"] == "research"
        assert len(result["subtasks"]) == 3
        assert result["iteration"] == 1

    def test_max_iterations_stops(self):
        agent = CoordinatorAgent(llm=_fake_llm(["unused"]))
        result = agent.run(_base_state(iteration=5, max_iterations=5))

        assert result["status"] == "completed"
        assert result["current_step"] == "done"

    def test_review_passed_completes(self):
        agent = CoordinatorAgent(llm=_fake_llm(["unused"]))
        result = agent.run(_base_state(iteration=2, review_passed=True))

        assert result["status"] == "completed"


class TestAnalysisAgent:
    def test_with_research_notes(self):
        response = json.dumps({
            "insights": [
                {"category": "trend", "title": "T1", "detail": "Detail 1"}
            ],
            "statistics": {"metric": "value"},
            "summary": "Summary text",
        })
        agent = AnalysisAgent(llm=_fake_llm([response]))
        result = agent.run(_base_state(research_notes=["note 1", "note 2"]))

        assert len(result["analysis_insights"]) == 1
        assert "TREND" in result["analysis_insights"][0]
        assert result["current_step"] == "report"

    def test_without_research_notes(self):
        agent = AnalysisAgent(llm=_fake_llm(["unused"]))
        result = agent.run(_base_state(research_notes=[]))

        assert result["current_step"] == "report"
        assert len(result["analysis_insights"]) == 1


class TestReportAgent:
    def test_generates_report(self):
        agent = ReportAgent(llm=_fake_llm(["# Test Report\n\nContent here."]))
        result = agent.run(_base_state(
            research_notes=["note"],
            analysis_insights=["insight"],
        ))

        assert result["report_markdown"].startswith("#")
        assert result["current_step"] == "review"


class TestReviewerAgent:
    def test_passes_good_report(self):
        response = json.dumps({
            "passed": True,
            "score": 8,
            "section_feedback": {},
            "issues": [],
            "suggestions": [],
        })
        agent = ReviewerAgent(llm=_fake_llm([response]))
        result = agent.run(_base_state(report_markdown="# Report\nContent"))

        assert result["review_passed"] is True

    def test_auto_passes_on_final_iteration(self):
        agent = ReviewerAgent(llm=_fake_llm(["unused"]))
        result = agent.run(_base_state(
            report_markdown="# Report",
            iteration=4,
            max_iterations=5,
        ))

        assert result["review_passed"] is True

    def test_fails_missing_report(self):
        agent = ReviewerAgent(llm=_fake_llm(["unused"]))
        result = agent.run(_base_state(report_markdown=""))

        assert result["review_passed"] is False
