"""
Research Agent — gathers information from the vector database and
produces structured research notes.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.agents.base import BaseAgent
from src.memory.state import ResearchState
from src.prompts.researcher import RESEARCHER_HUMAN, RESEARCHER_SYSTEM
from src.tools.vector_store import format_retrieved_context, retrieve

logger = logging.getLogger(__name__)


class ResearchAgent(BaseAgent):
    name = "researcher"

    def run(self, state: ResearchState) -> dict[str, Any]:
        """
        LangGraph node entry-point.

        Retrieves relevant documents from the vector store, sends them
        to the LLM for analysis, and returns research notes.
        """
        query = state.get("query", "")
        subtasks = state.get("subtasks", [])
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        logs: list[str] = [f"[{ts}] Researcher: starting research phase"]

        all_notes: list[str] = []
        all_sources: list[dict] = []

        research_subtasks = [
            st for st in subtasks if "research" in st.lower() or "gather" in st.lower()
        ]
        if not research_subtasks:
            research_subtasks = [f"Research the topic: {query}"]

        for subtask in research_subtasks:
            docs = retrieve(subtask)
            context = format_retrieved_context(docs)

            for doc in docs:
                all_sources.append({
                    "source": doc.metadata.get("source", "unknown"),
                    "preview": doc.page_content[:200],
                })

            logs.append(
                f"[{ts}] Researcher: retrieved {len(docs)} chunks for subtask: "
                f"'{subtask[:60]}...'"
            )

            raw = self.invoke_llm(
                RESEARCHER_SYSTEM,
                RESEARCHER_HUMAN.format(
                    query=query,
                    subtask=subtask,
                    context=context,
                ),
            )

            parsed = self.parse_json(raw)
            notes = parsed.get("research_notes", [])
            if not notes:
                notes = [raw[:500]]

            gaps = parsed.get("gaps", [])
            if gaps:
                logs.append(
                    f"[{ts}] Researcher: identified gaps: {', '.join(gaps[:3])}"
                )

            all_notes.extend(notes)

        logs.append(
            f"[{ts}] Researcher: produced {len(all_notes)} research notes total"
        )

        return {
            "research_notes": all_notes,
            "source_documents": all_sources,
            "current_step": "analysis",
            "logs": logs,
        }
