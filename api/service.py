"""
FastAPI service exposing the multi-agent research workflow.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from configs.settings import settings
from src.memory.state import ResearchState
from src.workflows.research_graph import research_workflow

logger = logging.getLogger(__name__)


# ── Request / Response schemas ───────────────────────────────────────────────

class ReportRequest(BaseModel):
    research_topic: str = Field(..., min_length=3, max_length=2000)
    max_iterations: int = Field(default=3, ge=1, le=10)


class ReportResponse(BaseModel):
    report: str
    research_notes: list[str]
    analysis_insights: list[str]
    logs: list[str]
    status: str
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    vector_db: str


# ── Application ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s",
    )
    logger.info("Multi-Agent Research System starting up")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Multi-Agent GenAI Research System",
    version="1.0.0",
    description="Autonomous multi-agent system for research, analysis, and report generation.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        vector_db=settings.vector_db,
    )


@app.post("/generate-report", response_model=ReportResponse)
async def generate_report(request: ReportRequest):
    """
    Execute the full multi-agent workflow and return the final report.
    """
    start = time.time()

    initial_state: ResearchState = {
        "query": request.research_topic,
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
        "max_iterations": request.max_iterations,
        "status": "running",
        "errors": [],
        "logs": [
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Workflow started for: {request.research_topic}"
        ],
        "messages": [],
    }

    try:
        final_state = research_workflow.invoke(initial_state)
    except Exception as exc:
        logger.exception("Workflow execution failed")
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = round(time.time() - start, 2)

    return ReportResponse(
        report=final_state.get("report_markdown", ""),
        research_notes=final_state.get("research_notes", []),
        analysis_insights=final_state.get("analysis_insights", []),
        logs=final_state.get("logs", []),
        status=final_state.get("status", "unknown"),
        elapsed_seconds=elapsed,
    )
