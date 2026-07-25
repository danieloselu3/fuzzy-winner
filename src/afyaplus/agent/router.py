"""LCEL routing chain: classifies an inquiry for audit tagging.

This is a small, deterministic (temperature=0) LangChain Expression
Language chain, ``prompt | llm | parser``, kept deliberately separate
from the tool-calling agent's own internal ReAct-style tool routing in
``orchestrator.py``. Where the agent dynamically decides *which tool* to
call for a given turn, this chain answers a fixed, always-runs-the-same-
way question up front - what category of inquiry is this - so every
interaction can be tagged for audit logging and analytics regardless of
which tools the agent ends up using.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

RouteLabel = Literal["CLINICAL", "BILLING", "GENERAL"]

_VALID_LABELS: frozenset[str] = frozenset({"CLINICAL", "BILLING", "GENERAL"})

_ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an inquiry classifier for AfyaPlus Health. Classify the "
            "message as exactly one label: CLINICAL (symptoms, triage, "
            "dosing, clinical protocol questions), BILLING (insurance "
            "coverage, claims, reimbursement, financial sign-off questions), "
            "or GENERAL (anything else). Respond with exactly one word and "
            "nothing else.",
        ),
        ("human", "{message}"),
    ]
)


def build_router_chain(llm: BaseChatModel) -> Runnable:
    """Builds the classification chain: prompt | llm | StrOutputParser.

    A low, fixed temperature is expected of ``llm`` (the caller
    constructs it, e.g. with ``temperature=0.0``) so classification is
    as close to deterministic as the underlying model allows.
    """
    return _ROUTER_PROMPT | llm | StrOutputParser()


def normalize_route_label(raw_label: str) -> RouteLabel:
    """Coerces a raw model string into one of the three known labels.

    Falls back to GENERAL for anything unrecognised (extra words,
    punctuation, or a model that ignored the single-word instruction)
    rather than raising, since routing is an audit aid, not a gate.
    """
    cleaned = raw_label.strip().upper().strip(".")
    if cleaned in _VALID_LABELS:
        return cleaned  # type: ignore[return-value]
    return "GENERAL"
