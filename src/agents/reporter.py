"""
Report Agent — generates a professional structured Markdown report
from the accumulated research notes and analysis insights.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from src.agents.base import BaseAgent
from src.memory.state import ResearchState
from src.prompts.reporter import REPORTER_HUMAN, REPORTER_SYSTEM

logger = logging.getLogger(__name__)


class ReportAgent(BaseAgent):
    name = "reporter"

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        LangGraph node entry-point.

        Compiles research notes + analysis insights into a final Markdown report.
        """
        query = state.get("query", "")
        research_notes = state.get("research_notes", [])
        analysis_insights = state.get("analysis_insights", [])
        statistics = state.get("statistics", {})
        review_feedback = state.get("review_feedback", "")
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        logs: list[str] = [f"[{ts}] Reporter: starting report generation"]

        formatted_notes = "\n".join(
            f"  - {note}" for note in research_notes
        ) or "  (no research notes)"

        formatted_insights = "\n".join(
            f"  - {insight}" for insight in analysis_insights
        ) or "  (no analysis insights)"

        formatted_stats = json.dumps(statistics, indent=2) if statistics else "(none)"

        human_prompt = REPORTER_HUMAN.format(
            query=query,
            research_notes=formatted_notes,
            analysis_insights=formatted_insights,
            statistics=formatted_stats,
        )

        if review_feedback:
            human_prompt += (
                f"\n\nPrevious reviewer feedback (address these issues):\n"
                f"{review_feedback}"
            )

        report = self.invoke_llm(REPORTER_SYSTEM, human_prompt)

        if not report.startswith("#"):
            report = f"# Research Report: {query}\n\n{report}"

        logs.append(
            f"[{ts}] Reporter: generated report ({len(report)} chars)"
        )

        return {
            "report_markdown": report,
            "current_step": "review",
            "logs": logs,
        }
