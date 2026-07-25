"""Top-level pipeline: mask -> route -> orchestrate -> demask.

This is the single seam both the CLI (``app.py``) and the test suite
exercise; it wires every architecture component together in the exact
order the brief's diagram specifies:

    raw input -> privacy-masking pipeline -> LangChain orchestration core
    (router tag + tool-calling agent with memory) -> compliance de-masking
    -> final grounded text view.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from afyaplus.agent.orchestrator import build_agent_with_memory
from afyaplus.agent.router import RouteLabel, build_router_chain, normalize_route_label
from afyaplus.config import settings
from afyaplus.privacy.masking import PrivacyMaskingPipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    """The compliance-de-masked answer plus audit metadata for one turn."""

    final_text: str
    route: RouteLabel
    pii_detected: bool


class AfyaPlusPipeline:
    """Wires privacy masking, routing, the orchestration agent, and
    de-masking into the single request/response flow the architecture
    diagram specifies.
    """

    def __init__(
        self,
        agent: Runnable | None = None,
        router: Runnable | None = None,
        masking: PrivacyMaskingPipeline | None = None,
        llm: BaseChatModel | None = None,
        tools: list[BaseTool] | None = None,
    ) -> None:
        self._masking = masking or PrivacyMaskingPipeline()

        # Only require a real API key / build a real ChatOpenAI instance
        # if the caller didn't already inject fakes for both seams (this
        # is what keeps the pipeline unit-testable with no network access).
        if agent is None or router is None:
            llm = llm or ChatOpenAI(
                model=settings.afyaplus_model,
                temperature=0.0,
                api_key=settings.require_api_key(),
            )

        self._agent = agent if agent is not None else build_agent_with_memory(llm=llm, tools=tools)
        self._router = router if router is not None else build_router_chain(llm)

        # Per-session accumulated masking vault. A masked token introduced
        # in an early turn can resurface verbatim in the agent's own chat
        # history on a later turn (e.g. "what phone number did I give
        # you?"); demasking that later turn needs every token ever minted
        # in the session, not just the ones newly found in that turn's raw
        # text, so the vault is kept and merged across calls rather than
        # rebuilt from scratch per call.
        self._session_vaults: dict[str, dict[str, str]] = {}

    async def handle(self, raw_text: str, session_id: str) -> PipelineResult:
        """Processes one inbound message end to end for the given session."""
        existing_vault = self._session_vaults.get(session_id, {})
        masking_result = self._masking.mask(raw_text, existing_vault=existing_vault)
        new_pii_detected = len(masking_result.vault) > len(existing_vault)
        self._session_vaults[session_id] = masking_result.vault

        route: RouteLabel = "GENERAL"
        try:
            raw_label = await self._router.ainvoke({"message": masking_result.masked_text})
            route = normalize_route_label(raw_label)
        except Exception:
            logger.exception("Router classification failed; defaulting to GENERAL")

        agent_response: Any = await self._agent.ainvoke(
            {"input": masking_result.masked_text},
            config={"configurable": {"session_id": session_id}},
        )
        masked_output = (
            agent_response.get("output", "")
            if isinstance(agent_response, dict)
            else str(agent_response)
        )

        final_text = self._masking.demask(masked_output, masking_result.vault)

        return PipelineResult(
            final_text=final_text,
            route=route,
            pii_detected=new_pii_detected,
        )
