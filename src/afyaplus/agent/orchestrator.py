"""LangChain orchestration core: a tool-calling agent with session memory.

Assembles the full tool space (grounded RAG retrieval, clinical math,
and the MCP insurance bridge) behind a single ``AgentExecutor``, wrapped
in ``RunnableWithMessageHistory`` so multi-turn context (e.g. "what did
I just ask about?") is tracked per ``session_id`` without the caller
managing history manually. This is component 2 of the architecture
diagram: raw (already-masked) input in, dynamic tool calling and
retrieval out.
"""

from __future__ import annotations

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from afyaplus.agent.memory import session_store
from afyaplus.agent.prompts import AGENT_PROMPT
from afyaplus.config import settings
from afyaplus.knowledge.retriever_tool import query_compliance_knowledge_vault
from afyaplus.tools.clinical_math import (
    calculate_bmi,
    calculate_facility_utilization,
    calculate_medication_volume,
    calculate_pediatric_weight_dose,
)
from afyaplus.tools.mcp_bridge import verify_insurance_and_claims


def default_tools() -> list[BaseTool]:
    """The agent's full tool space, kept intentionally small.

    Every extra tool adds description text the model must weigh when
    deciding what to call; beyond a handful, accuracy degrades. Six
    tools here - one grounded-retrieval tool, four narrowly-scoped math
    tools, and one external-system bridge - covers every capability the
    brief asks for without speculative additions.
    """
    return [
        query_compliance_knowledge_vault,
        calculate_medication_volume,
        calculate_pediatric_weight_dose,
        calculate_bmi,
        calculate_facility_utilization,
        verify_insurance_and_claims,
    ]


def default_llm() -> BaseChatModel:
    return ChatOpenAI(
        model=settings.afyaplus_model,
        temperature=0.0,
        api_key=settings.require_api_key(),
    )


def build_agent_executor(
    llm: BaseChatModel | None = None, tools: list[BaseTool] | None = None
) -> AgentExecutor:
    """Builds the tool-calling agent + executor (no memory wrapper yet).

    Accepts an injected ``llm``/``tools`` for testability - a fake chat
    model can stand in for ``ChatOpenAI`` without any network access.
    """
    llm = llm or default_llm()
    tools = tools if tools is not None else default_tools()
    agent = create_tool_calling_agent(llm, tools, AGENT_PROMPT)
    return AgentExecutor(
        agent=agent, tools=tools, verbose=False, handle_parsing_errors=True
    )


def build_agent_with_memory(
    llm: BaseChatModel | None = None, tools: list[BaseTool] | None = None
) -> RunnableWithMessageHistory:
    """Wraps the agent executor with per-session ``RunnableWithMessageHistory``."""
    executor = build_agent_executor(llm=llm, tools=tools)
    return RunnableWithMessageHistory(
        executor,
        session_store.get_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )
