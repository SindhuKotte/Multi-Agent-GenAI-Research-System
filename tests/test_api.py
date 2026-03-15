"""Tests for the FastAPI endpoints."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_community.chat_models import FakeListChatModel

from api.service import app

client = TestClient(app)


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


@patch("src.tools.llm_factory.get_llm")
@patch("src.agents.researcher.retrieve", return_value=[])
@patch("src.agents.researcher.format_retrieved_context", return_value="(no docs)")
def test_generate_report_endpoint(mock_ctx, mock_retrieve, mock_get_llm):
    """POST /generate-report should return a structured response."""
    responses = [
        json.dumps({
            "interpreted_query": "test",
            "subtasks": ["Research test"],
            "execution_order": "sequential",
        }),
        json.dumps({
            "research_notes": ["Note A"],
            "confidence": "high",
            "gaps": [],
        }),
        json.dumps({
            "insights": [{"category": "trend", "title": "T", "detail": "D"}],
            "statistics": {},
            "summary": "S",
        }),
        "# Report\n\n## Executive Summary\nTest.",
        json.dumps({"passed": True, "score": 9, "section_feedback": {}, "issues": [], "suggestions": []}),
        json.dumps({"interpreted_query": "done", "subtasks": [], "execution_order": "sequential"}),
    ]
    mock_get_llm.return_value = FakeListChatModel(responses=responses)

    resp = client.post(
        "/generate-report",
        json={"research_topic": "test topic", "max_iterations": 2},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert "report" in data
    assert data["elapsed_seconds"] >= 0
