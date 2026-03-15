"""
Coordinator Agent — the orchestrator of the multi-agent workflow.

Parses the user query, decomposes it into subtasks, and manages the
execution state throughout the workflow graph.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.agents.base import BaseAgent
from src.memory.state import ResearchState
from src.prompts.coordinator import COORDINATOR_HUMAN, COORDINATOR_SYSTEM

logger = logging.getLogger(__name__)


class CoordinatorAgent(BaseAgent):
    name = "coordinator"

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        LangGraph node entry-point.

        Reads the query from state, calls the LLM for task decomposition,
        and returns the updated state fields.
        """
        query = state.get("query", "")
        iteration = state.get("iteration", 0)
        max_iters = state.get("max_iterations", 5)

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        logs: list[str] = [f"[{ts}] Coordinator: starting iteration {iteration + 1}"]

        if iteration >= max_iters:
            logs.append(f"[{ts}] Coordinator: max iterations reached — stopping.")
            return {
                "status": "completed",
                "current_step": "done",
                "logs": logs,
                "iteration": iteration,
            }

        # On the first pass, decompose the query into subtasks
        if iteration == 0:
            raw = self.invoke_llm(
                COORDINATOR_SYSTEM,
                COORDINATOR_HUMAN.format(query=query),
            )
            parsed = self.parse_json(raw)

            subtasks = parsed.get("subtasks", [
                f"Research the topic: {query}",
                f"Analyze findings about: {query}",
                f"Generate a report on: {query}",
            ])
            interpreted = parsed.get("interpreted_query", query)

            logs.append(f"[{ts}] Coordinator: interpreted query as '{interpreted}'")
            logs.append(f"[{ts}] Coordinator: decomposed into {len(subtasks)} subtasks")

            return {
                "subtasks": subtasks,
                "current_step": "research",
                "iteration": iteration + 1,
                "status": "running",
                "logs": logs,
            }

        # On subsequent passes (after reviewer feedback) decide next action
        review_passed = state.get("review_passed", False)
        if review_passed:
            logs.append(f"[{ts}] Coordinator: review passed — workflow complete.")
            return {
                "current_step": "done",
                "status": "completed",
                "logs": logs,
                "iteration": iteration,
            }

        logs.append(f"[{ts}] Coordinator: review not passed — triggering revision loop.")
        return {
            "current_step": "research",
            "iteration": iteration + 1,
            "status": "running",
            "logs": logs,
        }
