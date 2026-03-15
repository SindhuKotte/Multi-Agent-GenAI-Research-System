"""
Analysis Agent — synthesizes research notes into structured insights,
identifies trends, risks, and opportunities.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.agents.base import BaseAgent
from src.memory.state import ResearchState
from src.prompts.analyst import ANALYST_HUMAN, ANALYST_SYSTEM

logger = logging.getLogger(__name__)


class AnalysisAgent(BaseAgent):
    name = "analyst"

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        LangGraph node entry-point.

        Takes the accumulated research notes, asks the LLM to find patterns,
        and returns structured analytical insights.
        """
        query = state.get("query", "")
        research_notes = state.get("research_notes", [])
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        logs: list[str] = [f"[{ts}] Analyst: starting analysis phase"]

        if not research_notes:
            logs.append(f"[{ts}] Analyst: no research notes available — skipping")
            return {
                "current_step": "report",
                "logs": logs,
                "analysis_insights": [
                    "No research notes were available for analysis."
                ],
            }

        formatted_notes = "\n".join(
            f"  {i}. {note}" for i, note in enumerate(research_notes, 1)
        )

        raw = self.invoke_llm(
            ANALYST_SYSTEM,
            ANALYST_HUMAN.format(query=query, research_notes=formatted_notes),
        )

        parsed = self.parse_json(raw)

        insights_raw = parsed.get("insights", [])
        insights: list[str] = []
        for item in insights_raw:
            if isinstance(item, dict):
                cat = item.get("category", "observation")
                title = item.get("title", "Untitled")
                detail = item.get("detail", "")
                insights.append(f"[{cat.upper()}] {title}: {detail}")
            else:
                insights.append(str(item))

        if not insights:
            insights = [parsed.get("summary", raw[:500])]

        statistics = parsed.get("statistics", {})

        logs.append(
            f"[{ts}] Analyst: produced {len(insights)} insights, "
            f"{len(statistics)} statistics"
        )

        return {
            "analysis_insights": insights,
            "statistics": statistics,
            "current_step": "report",
            "logs": logs,
        }
