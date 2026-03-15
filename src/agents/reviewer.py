"""
Reviewer Agent — critiques the generated report for completeness,
hallucination, and quality.  Decides if the report passes or needs revision.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.agents.base import BaseAgent
from src.memory.state import ResearchState
from src.prompts.reviewer import REVIEWER_HUMAN, REVIEWER_SYSTEM

logger = logging.getLogger(__name__)


class ReviewerAgent(BaseAgent):
    name = "reviewer"

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        LangGraph node entry-point.

        Evaluates the report and returns pass/fail with structured feedback.
        """
        query = state.get("query", "")
        research_notes = state.get("research_notes", [])
        analysis_insights = state.get("analysis_insights", [])
        report_markdown = state.get("report_markdown", "")
        iteration = state.get("iteration", 0)
        max_iters = state.get("max_iterations", 5)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        logs: list[str] = [f"[{ts}] Reviewer: starting review (iteration {iteration})"]

        if not report_markdown:
            logs.append(f"[{ts}] Reviewer: no report to review")
            return {
                "review_passed": False,
                "review_feedback": "No report was generated.",
                "current_step": "coordinator",
                "logs": logs,
            }

        # On the last allowed iteration, auto-pass to avoid infinite loops
        if iteration >= max_iters - 1:
            logs.append(
                f"[{ts}] Reviewer: final iteration — auto-passing to avoid loop"
            )
            return {
                "review_passed": True,
                "review_feedback": "Auto-approved on final iteration.",
                "current_step": "coordinator",
                "logs": logs,
            }

        formatted_notes = "\n".join(f"  - {n}" for n in research_notes) or "(none)"
        formatted_insights = "\n".join(
            f"  - {i}" for i in analysis_insights
        ) or "(none)"

        raw = self.invoke_llm(
            REVIEWER_SYSTEM,
            REVIEWER_HUMAN.format(
                query=query,
                research_notes=formatted_notes,
                analysis_insights=formatted_insights,
                report_markdown=report_markdown,
            ),
        )

        parsed = self.parse_json(raw)

        passed = parsed.get("passed", False)
        score = parsed.get("score", 0)
        issues = parsed.get("issues", [])
        suggestions = parsed.get("suggestions", [])

        # Build feedback string for the reporter if revision is needed
        feedback_parts: list[str] = []
        if issues:
            feedback_parts.append("Issues:\n" + "\n".join(f"  - {i}" for i in issues))
        if suggestions:
            feedback_parts.append(
                "Suggestions:\n" + "\n".join(f"  - {s}" for s in suggestions)
            )
        feedback = "\n\n".join(feedback_parts) or "No specific feedback."

        logs.append(
            f"[{ts}] Reviewer: score={score}/10, passed={passed}, "
            f"{len(issues)} issues found"
        )

        return {
            "review_passed": passed,
            "review_feedback": feedback,
            "current_step": "coordinator",
            "logs": logs,
        }
