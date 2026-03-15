"""
Streamlit UI for the Multi-Agent GenAI Research System.
"""

from __future__ import annotations

import sys
from pathlib import Path

import requests
import streamlit as st

# Ensure project root is on sys.path so local imports work when running via
# `streamlit run ui/app.py` from the project root.
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

API_URL = "http://localhost:8000"

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔬",
    layout="wide",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    max_iterations = st.slider(
        "Max workflow iterations",
        min_value=1,
        max_value=10,
        value=3,
    )
    st.divider()
    st.markdown(
        "**Architecture**: Coordinator → Researcher → Analyst → Reporter → Reviewer"
    )
    st.markdown("Built with LangGraph, FastAPI, and Streamlit")

# ── Main area ────────────────────────────────────────────────────────────────

st.title("🔬 Multi-Agent GenAI Research System")
st.markdown(
    "Enter a research topic below and the multi-agent system will "
    "autonomously research, analyze, and generate a professional report."
)

topic = st.text_area(
    "Research Topic",
    placeholder="e.g. Compare transformer architectures for NLP: BERT vs GPT vs T5",
    height=100,
)

col1, col2 = st.columns([1, 4])
with col1:
    generate_btn = st.button("🚀 Generate Report", type="primary", use_container_width=True)

if generate_btn and topic.strip():
    with st.status("Running multi-agent workflow...", expanded=True) as status_ui:
        st.write("📋 Sending request to backend...")

        try:
            resp = requests.post(
                f"{API_URL}/generate-report",
                json={
                    "research_topic": topic.strip(),
                    "max_iterations": max_iterations,
                },
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the backend API. "
                "Make sure `uvicorn api.service:app` is running on port 8000."
            )
            st.stop()
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

        status_ui.update(label="Workflow complete!", state="complete", expanded=False)

    # ── Results ──────────────────────────────────────────────────────────
    tab_report, tab_notes, tab_insights, tab_logs = st.tabs(
        ["📄 Report", "📝 Research Notes", "💡 Analysis Insights", "📊 Logs"]
    )

    with tab_report:
        st.markdown(data.get("report", "*No report generated.*"))

    with tab_notes:
        notes = data.get("research_notes", [])
        if notes:
            for i, note in enumerate(notes, 1):
                st.markdown(f"**{i}.** {note}")
        else:
            st.info("No research notes collected.")

    with tab_insights:
        insights = data.get("analysis_insights", [])
        if insights:
            for i, insight in enumerate(insights, 1):
                st.markdown(f"**{i}.** {insight}")
        else:
            st.info("No analysis insights produced.")

    with tab_logs:
        logs = data.get("logs", [])
        if logs:
            st.code("\n".join(logs), language="text")
        else:
            st.info("No logs available.")

    st.caption(
        f"Status: **{data.get('status', 'N/A')}** | "
        f"Elapsed: **{data.get('elapsed_seconds', 0)}s**"
    )

elif generate_btn:
    st.warning("Please enter a research topic.")
