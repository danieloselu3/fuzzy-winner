"""Unit tests for the LCEL routing chain.

Uses LangChain's GenericFakeChatModel in place of ChatOpenAI so this
runs with no API key and no network access.
"""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from afyaplus.agent.router import build_router_chain, normalize_route_label


def _fake_llm(reply: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=reply)]))


async def test_router_chain_classifies_clinical_inquiry() -> None:
    chain = build_router_chain(_fake_llm("CLINICAL"))
    result = await chain.ainvoke(
        {"message": "My child has a fever, what dose of paracetamol should I give?"}
    )
    assert normalize_route_label(result) == "CLINICAL"


async def test_router_chain_classifies_billing_inquiry() -> None:
    chain = build_router_chain(_fake_llm("BILLING"))
    result = await chain.ainvoke({"message": "Why was my claim denied?"})
    assert normalize_route_label(result) == "BILLING"


def test_normalize_route_label_handles_whitespace_case_and_punctuation() -> None:
    assert normalize_route_label("  clinical\n") == "CLINICAL"
    assert normalize_route_label("Billing.") == "BILLING"


def test_normalize_route_label_falls_back_to_general_for_unknown_output() -> None:
    assert normalize_route_label("I'm not sure") == "GENERAL"
