"""Tests for the shared memory / state layer."""

import pytest

from src.memory.state import ResearchState, SharedMemory


class TestSharedMemory:
    def test_create_initializes_all_fields(self):
        mem = SharedMemory.create("test query")
        state = mem.to_dict()

        assert state["query"] == "test query"
        assert state["status"] == "running"
        assert state["iteration"] == 0
        assert state["max_iterations"] == 5
        assert isinstance(state["research_notes"], list)
        assert isinstance(state["logs"], list)
        assert len(state["logs"]) == 1

    def test_custom_max_iterations(self):
        mem = SharedMemory.create("q", max_iterations=10)
        assert mem.state["max_iterations"] == 10

    def test_log_appends(self):
        mem = SharedMemory.create("q")
        mem.log("first")
        mem.log("second")
        assert len(mem.state["logs"]) == 3  # 1 initial + 2 new

    def test_add_research_note(self):
        mem = SharedMemory.create("q")
        mem.add_research_note("note A")
        mem.add_research_note("note B")
        assert mem.state["research_notes"] == ["note A", "note B"]

    def test_add_analysis_insight(self):
        mem = SharedMemory.create("q")
        mem.add_analysis_insight("insight 1")
        assert mem.state["analysis_insights"] == ["insight 1"]

    def test_set_report(self):
        mem = SharedMemory.create("q")
        mem.set_report("# Report")
        assert mem.state["report_markdown"] == "# Report"
