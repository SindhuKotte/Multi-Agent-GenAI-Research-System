"""
Base agent class providing shared functionality for all agents.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.tools.llm_factory import get_fake_llm_for_agent, get_llm

logger = logging.getLogger(__name__)


class BaseAgent:
    """Common base for every agent in the system."""

    name: str = "base"

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        if llm is not None:
            self.llm = llm
        else:
            real = get_llm()
            # If the real LLM is a fake (no API keys), give each agent
            # its own role-specific FakeLLM with tailored responses.
            from langchain_community.chat_models import FakeListChatModel

            if isinstance(real, FakeListChatModel):
                self.llm = get_fake_llm_for_agent(self.name)
            else:
                self.llm = real

    def invoke_llm(self, system_prompt: str, human_prompt: str) -> str:
        """Send a system + human message pair and return the raw text."""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
        response = self.llm.invoke(messages)
        return response.content

    @staticmethod
    def parse_json(text: str) -> dict[str, Any]:
        """
        Robustly extract JSON from LLM output that may contain markdown
        fences or preamble text.
        """
        fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)

        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group())
            logger.error("Failed to parse JSON from LLM output: %s", text[:200])
            return {}
