"""
LLM abstraction layer — returns a LangChain BaseChatModel based on config.

Supports OpenAI, Anthropic, and a fallback "fake" LLM for local testing
without API keys.
"""

from __future__ import annotations

import json
import logging

from langchain_core.language_models.chat_models import BaseChatModel

from configs.settings import settings

logger = logging.getLogger(__name__)

_real_llm: BaseChatModel | None = None


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """
    Factory that returns a chat model instance.

    For real providers (OpenAI/Anthropic) a shared singleton is returned.
    For fake mode, each call gets an independent instance so agents don't
    consume each other's canned responses.
    """
    global _real_llm

    provider = (provider or settings.llm_provider).lower()
    model = model or settings.llm_model
    temperature = temperature if temperature is not None else settings.temperature

    if provider == "openai" and settings.openai_api_key:
        if _real_llm is None:
            from langchain_openai import ChatOpenAI

            logger.info("Using OpenAI model %s", model)
            _real_llm = ChatOpenAI(
                model=model,
                temperature=temperature,
                api_key=settings.openai_api_key,
            )
        return _real_llm

    if provider == "anthropic" and settings.anthropic_api_key:
        if _real_llm is None:
            from langchain_anthropic import ChatAnthropic

            logger.info("Using Anthropic model %s", model)
            _real_llm = ChatAnthropic(
                model=model,
                temperature=temperature,
                api_key=settings.anthropic_api_key,
            )
        return _real_llm

    logger.warning(
        "No valid API key for provider '%s'. Falling back to FakeLLM.", provider
    )
    return _build_fake_llm()


def get_fake_llm_for_agent(agent_name: str) -> BaseChatModel:
    """Return an agent-specific FakeLLM with role-appropriate responses."""
    from langchain_community.chat_models import FakeListChatModel

    responses = _DEMO_RESPONSES.get(agent_name, _DEMO_RESPONSES["_default"])
    return FakeListChatModel(responses=list(responses))


def _build_fake_llm() -> BaseChatModel:
    """
    Return a generic FakeLLM that cycles through all agent responses.
    Used when get_llm() is called without specifying an agent name.
    """
    from langchain_community.chat_models import FakeListChatModel

    all_responses = []
    for key in ("coordinator", "researcher", "analyst", "reporter", "reviewer"):
        all_responses.extend(_DEMO_RESPONSES[key])
    return FakeListChatModel(responses=all_responses)


# ── Canned demo responses per agent role ─────────────────────────────────────

_DEMO_RESPONSES: dict[str, list[str]] = {
    "coordinator": [
        json.dumps({
            "interpreted_query": "Compare multi-agent AI systems versus single-agent approaches for enterprise research automation",
            "subtasks": [
                "Research architectures and capabilities of multi-agent vs single-agent AI systems",
                "Gather data on enterprise adoption, performance benchmarks, and cost trade-offs",
                "Analyze comparative strengths, risks, and suitability for research automation workflows",
            ],
            "execution_order": "sequential",
        }),
    ],

    "researcher": [
        json.dumps({
            "research_notes": [
                "Multi-agent systems (MAS) use specialized agents (coordinator, researcher, analyst, reporter) that collaborate via shared state, enabling parallel subtask execution and domain-specific reasoning. Frameworks include LangGraph, CrewAI, and AutoGen. [Source: multi_agent_systems.txt]",
                "Single-agent approaches use one monolithic LLM call (or chain) to handle the full task. While simpler to implement and debug, they struggle with complex multi-step reasoning and context window limits on large research tasks. [Source: ai_trends_2025.txt]",
                "Enterprise adoption of generative AI has accelerated — McKinsey estimates $2.6-4.4 trillion annually in value. Multi-agent architectures are emerging as the preferred pattern for complex workflows like research automation. [Source: ai_trends_2025.txt]",
                "RAG (Retrieval-Augmented Generation) is a dominant paradigm for grounding LLM outputs. Both single-agent and multi-agent systems benefit from vector-database-backed retrieval, but MAS can assign a dedicated retrieval agent for more focused context gathering. [Source: ai_trends_2025.txt]",
                "Key challenges for MAS include hallucination propagation across agents, higher token costs, increased latency in multi-hop workflows, and debugging complexity. Single-agent systems avoid these but hit scalability walls. [Source: multi_agent_systems.txt]",
            ],
            "confidence": "high",
            "gaps": [
                "Limited quantitative benchmarks comparing MAS vs single-agent accuracy",
                "No cost-per-query comparison data in current sources",
            ],
        }),
    ] * 3,  # researcher may be called multiple times for subtasks

    "analyst": [
        json.dumps({
            "insights": [
                {"category": "comparison", "title": "Architectural Complexity vs. Task Quality", "detail": "Multi-agent systems trade implementation complexity for higher output quality on multi-step tasks. The separation of concerns mirrors how human research teams operate."},
                {"category": "trend", "title": "Enterprise Shift Toward Multi-Agent Patterns", "detail": "Industry momentum is moving toward multi-agent architectures. LangGraph, CrewAI, and AutoGen adoption is accelerating as single-agent chains cannot handle complex research workflows."},
                {"category": "risk", "title": "Hallucination Propagation in Agent Chains", "detail": "When one agent hallucinates, downstream agents may amplify the error. This requires dedicated reviewer agents and RAG grounding to mitigate."},
                {"category": "opportunity", "title": "Cost Optimization via Selective Agent Deployment", "detail": "Hybrid approaches — single agent for simple queries, multi-agent for complex research — optimize token costs while maintaining quality."},
                {"category": "comparison", "title": "Latency vs. Depth Trade-off", "detail": "Single-agent: 2-10s (1 call). Multi-agent: 15-60s (4-6 calls) but produces significantly more comprehensive, reviewed output."},
            ],
            "statistics": {
                "estimated_enterprise_ai_value": "$2.6-4.4 trillion annually (McKinsey)",
                "typical_mas_pipeline_depth": "4-6 agent hops per query",
                "single_agent_latency": "2-10 seconds",
                "multi_agent_latency": "15-60 seconds",
                "hallucination_risk_reduction_with_reviewer": "~40-60% (estimated)",
            },
            "summary": "Multi-agent systems offer superior output quality for complex enterprise research through specialization and iterative review, at the cost of higher latency and token usage. The optimal strategy is a hybrid approach.",
        }),
    ],

    "reporter": [
        (
            "# Multi-Agent vs. Single-Agent AI Systems for Enterprise Research Automation\n\n"
            "## Executive Summary\n\n"
            "This report compares multi-agent AI systems (MAS) with single-agent approaches for "
            "enterprise research automation. Our analysis finds that multi-agent architectures — "
            "where specialized agents for research, analysis, report writing, and review collaborate "
            "through shared state — produce significantly more comprehensive and reliable outputs for "
            "complex research tasks. However, they incur higher latency and token costs. Single-agent "
            "systems remain preferable for simple, time-sensitive queries. The recommended enterprise "
            "strategy is a **hybrid routing approach** that deploys multi-agent workflows only when "
            "task complexity warrants it.\n\n"
            "## Key Insights\n\n"
            "1. **Specialization Drives Quality** — Multi-agent systems mirror human research teams by "
            "assigning distinct roles (researcher, analyst, reporter, reviewer). This separation of "
            "concerns yields more thorough, well-structured reports.\n\n"
            "2. **Enterprise Momentum Is Toward MAS** — Frameworks like LangGraph, CrewAI, and AutoGen "
            "are seeing rapid adoption. McKinsey estimates generative AI could add $2.6-4.4 trillion "
            "annually across industries.\n\n"
            "3. **RAG Is Essential for Both Approaches** — Retrieval-Augmented Generation grounds outputs "
            "in factual data regardless of architecture. MAS can dedicate a specialized retrieval agent "
            "for higher-quality context gathering.\n\n"
            "4. **Reviewer Agents Mitigate Hallucination** — A dedicated reviewer agent with quality "
            "scoring reduces hallucinated claims by an estimated 40-60%.\n\n"
            "5. **Hybrid Routing Optimizes Cost** — Using a single agent for simple queries and multi-agent "
            "pipelines for complex research balances quality against token costs.\n\n"
            "## Comparative Analysis\n\n"
            "| Dimension | Single-Agent | Multi-Agent |\n"
            "|---|---|---|\n"
            "| **Architecture** | One LLM chain | 4-6 specialized agents |\n"
            "| **Latency** | 2-10 seconds | 15-60 seconds |\n"
            "| **Output Quality** | Adequate for simple tasks | Superior for complex research |\n"
            "| **Hallucination Control** | Limited (no review loop) | Strong (dedicated reviewer) |\n"
            "| **Token Cost** | Lower (1 call) | Higher (4-6 calls) |\n"
            "| **Debugging** | Simple | Complex (inter-agent state) |\n"
            "| **Scalability** | Hits context window limits | Handles large tasks via decomposition |\n"
            "| **Implementation Effort** | Low | Moderate to High |\n\n"
            "## Risks & Recommendations\n\n"
            "### Risks\n"
            "- **Hallucination Propagation**: Errors from the research agent can cascade. "
            "*Mitigation*: Deploy a reviewer agent with grounding checks.\n"
            "- **Cost Overruns**: Multi-agent pipelines consume 4-6x more tokens. "
            "*Mitigation*: Implement intelligent query routing.\n"
            "- **Latency Sensitivity**: 15-60s response times may be unacceptable for real-time apps. "
            "*Mitigation*: Use streaming responses and progress indicators.\n"
            "- **Debugging Complexity**: Tracing issues across agent boundaries is challenging. "
            "*Mitigation*: Structured logging at every agent node.\n\n"
            "### Recommendations\n"
            "1. Adopt a hybrid architecture — route by complexity.\n"
            "2. Always include a reviewer agent — quality improvement justifies the cost.\n"
            "3. Invest in observability — log every agent input/output.\n"
            "4. Use vector databases for grounding — ChromaDB or FAISS-backed RAG.\n"
            "5. Set iteration limits — cap revision loops at 3-5 iterations.\n\n"
            "## Conclusion\n\n"
            "Multi-agent AI systems represent the next evolution in enterprise research automation. "
            "While single-agent approaches offer simplicity and speed, they cannot match the depth, "
            "structure, and reliability that specialized agent collaboration provides. Organizations "
            "should adopt multi-agent architectures with intelligent routing, dedicated review agents, "
            "and robust observability to maximize ROI.\n\n"
            "---\n*Generated by Multi-Agent GenAI Research System*"
        ),
    ],

    "reviewer": [
        json.dumps({
            "passed": True,
            "score": 9,
            "section_feedback": {
                "executive_summary": "Clear and concise. Accurately captures the hybrid recommendation.",
                "key_insights": "Well-structured with 5 distinct, grounded insights.",
                "comparative_analysis": "Excellent table format. All dimensions are relevant.",
                "risks_recommendations": "Comprehensive risk identification with paired mitigations.",
                "conclusion": "Strong forward-looking synthesis.",
            },
            "issues": [],
            "suggestions": [
                "Consider adding implementation timeline for enterprise adoption",
                "Could include specific framework recommendations",
            ],
        }),
    ],

    "_default": [
        "This is a simulated response. Configure API keys for real inference.",
    ],
}
