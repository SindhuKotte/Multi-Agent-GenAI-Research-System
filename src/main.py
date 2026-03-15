"""
CLI entry-point to run the full research workflow from the terminal.

Usage:
    python -m src.main "Your research topic here"
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from configs.settings import settings
from src.memory.state import ResearchState
from src.workflows.research_graph import research_workflow

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def run_workflow(query: str, max_iterations: int = 3) -> dict:
    """Execute the research workflow and return the final state."""
    initial_state: ResearchState = {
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
        "logs": [
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Workflow started for: {query}"
        ],
        "messages": [],
    }

    return research_workflow.invoke(initial_state)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m src.main \"<research topic>\"")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    print(f"\n{'='*60}")
    print(f"  Multi-Agent Research System")
    print(f"  Query: {query}")
    print(f"{'='*60}\n")

    start = time.time()
    result = run_workflow(query)
    elapsed = round(time.time() - start, 2)

    print(f"\n{'─'*60}")
    print(f"  STATUS: {result.get('status', 'unknown')}")
    print(f"  TIME:   {elapsed}s")
    print(f"{'─'*60}\n")

    report = result.get("report_markdown", "")
    if report:
        print(report)
    else:
        print("(No report was generated)")

    print(f"\n{'─'*60}")
    print("  LOGS:")
    for log in result.get("logs", []):
        print(f"    {log}")
    print(f"{'─'*60}")


if __name__ == "__main__":
    main()
