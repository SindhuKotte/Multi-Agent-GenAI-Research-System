# Multi-Agent GenAI Research System

A production-style multi-agent system that autonomously performs research, analytical reasoning, and structured report generation using LangGraph, FastAPI, and Streamlit.

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────┐
│  Coordinator     │  Parses query, decomposes into subtasks,
│  Agent           │  manages workflow state & iteration control
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Research        │  Retrieves context from vector DB,
│  Agent           │  summarizes findings, stores research notes
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Analysis        │  Synthesizes notes, identifies trends/risks,
│  Agent           │  produces structured analytical insights
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Report          │  Generates professional Markdown report with
│  Agent           │  executive summary, insights, analysis, risks
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Reviewer        │  Critiques report, detects hallucinations,
│  Agent           │  triggers rewrite loop if quality < threshold
└────────┬────────┘
         │
    ┌────┴────┐
    │ Passed? │
    └────┬────┘
     Yes │  No ──► Back to Coordinator (max N iterations)
         │
         ▼
    Final Report
```

## Workflow Graph (LangGraph)

The system uses a **graph-based workflow** with conditional routing:

- **Nodes**: Each agent is a node in the directed graph
- **Edges**: Sequential flow with conditional branches
- **Loop**: Reviewer can reject → Coordinator re-routes through the pipeline
- **Safeguard**: Maximum iteration limit prevents infinite loops

## Project Structure

```
multi-agent-genai-research-system/
├── src/
│   ├── agents/          # All agent implementations
│   │   ├── base.py      # Base agent class with shared LLM/JSON utilities
│   │   ├── coordinator.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   ├── reporter.py
│   │   └── reviewer.py
│   ├── tools/           # LLM factory, vector store, ingestion
│   │   ├── llm_factory.py
│   │   ├── vector_store.py
│   │   └── ingest.py
│   ├── workflows/       # LangGraph workflow definition
│   │   └── research_graph.py
│   ├── memory/          # Shared state / memory layer
│   │   └── state.py
│   ├── prompts/         # Separated prompt templates per agent
│   │   ├── coordinator.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   ├── reporter.py
│   │   └── reviewer.py
│   └── main.py          # CLI entry-point
├── api/
│   └── service.py       # FastAPI backend
├── ui/
│   └── app.py           # Streamlit frontend
├── configs/
│   └── settings.py      # Pydantic settings from .env
├── data/
│   └── sample_docs/     # Sample documents for ingestion
├── tests/               # Pytest test suite
├── requirements.txt
├── .env.example
└── README.md
```

## Tech Stack

| Component | Technology |
|---|---|
| Agent Framework | LangGraph |
| LLM Providers | OpenAI / Anthropic (abstracted) |
| Vector Database | ChromaDB / FAISS |
| Backend API | FastAPI |
| Frontend UI | Streamlit |
| Data Analysis | Pandas / NumPy |
| Configuration | Pydantic Settings |
| Testing | Pytest |

## Setup Instructions

### 1. Clone and Install

```bash
cd multi-agent-genai-research-system
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Ingest Sample Documents

```bash
python -m src.tools.ingest
```

### 4. Run via CLI

```bash
python -m src.main "Compare transformer architectures: BERT vs GPT vs T5"
```

### 5. Run the API Server

```bash
uvicorn api.service:app --reload --port 8000
```

### 6. Run the Streamlit UI

```bash
streamlit run ui/app.py
```

### 7. Run Tests

```bash
pytest tests/ -v
```

## API Reference

### `POST /generate-report`

**Request:**
```json
{
  "research_topic": "Impact of AI on healthcare",
  "max_iterations": 3
}
```

**Response:**
```json
{
  "report": "# Research Report: ...",
  "research_notes": ["..."],
  "analysis_insights": ["..."],
  "logs": ["..."],
  "status": "completed",
  "elapsed_seconds": 12.5
}
```

### `GET /health`

Returns system health status, configured LLM provider, and vector DB type.

## Demo Mode

The system works **without API keys** using a built-in FakeLLM. Set your `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env` to enable real model inference.

## Screenshots

### Topic Input
Enter a research topic and configure workflow iterations via the sidebar. The system shows the full agent pipeline (Coordinator → Researcher → Analyst → Reporter → Reviewer) in the sidebar.

![Topic Input](screenshots/Screenshot_1.png)

### Generated Report
After clicking "Generate Report", the multi-agent workflow executes end-to-end and produces a professional Markdown report with Executive Summary, Key Insights, Comparative Analysis, Risks & Recommendations, and Conclusion.

![Generated Report](screenshots/Screenshot_2.png)

### Research Notes
The Research Notes tab displays all findings extracted by the Research Agent from the vector database, with source attribution for each note.

![Research Notes](screenshots/Screenshot_3.png)

### Analysis Insights
The Analysis Insights tab shows structured analytical outputs from the Analysis Agent — categorized as comparisons, trends, risks, and opportunities — along with workflow status and elapsed time.

![Analysis Insights](screenshots/Screenshot_4.png)

## License

MIT
