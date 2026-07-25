"""Bridges the AfyaPlus insurance MCP server into the LangChain tool space.

Mirrors the LlamaIndex bridging pattern used in ``knowledge/retriever_tool.py``:
an external capability, here an MCP server rather than a vector index, is
wrapped as a single LangChain tool so the orchestration agent can reach
it through the same tool-calling interface it uses for everything else,
without knowing anything about the MCP protocol underneath.
"""

from __future__ import annotations

import logging
import sys

from langchain_core.tools import tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)

_SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=["-m", "afyaplus.mcp_server.insurance_server"],
)


async def call_insurance_tool(tool_name: str, arguments: dict[str, str]) -> str:
    """Open a fresh MCP session, call one tool, and close the session.

    A new stdio session per call costs a subprocess start on the latency
    path; the production follow-up is a pooled/persistent session (see
    README "Known tradeoffs"). Per-call sessions keep this build simple
    and match how the course teaches the discovery-and-call pattern end
    to end (lab15_mcp_client.py).
    """
    async with stdio_client(_SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            text_chunks = [
                block.text for block in result.content if hasattr(block, "text")
            ]
            return "\n".join(text_chunks) if text_chunks else "No content returned."


@tool
async def verify_insurance_and_claims(
    member_id: str, service_code: str = "", claim_id: str = ""
) -> str:
    """Verifies AfyaPlus member insurance coverage and/or claim status via
    the live insurance MCP server.

    Use this tool for real-time membership and claims questions: whether
    a member's policy is active and covers a service category, or the
    current status and amount of a specific claim. Do NOT use this tool
    for general policy questions like coverage tiers or reimbursement
    timelines (use the knowledge vault tool instead).

    Args:
        member_id: AfyaPlus member ID, e.g. "AP-100234". Required for a
            coverage check.
        service_code: Service category to check coverage for, e.g.
            "OUTPATIENT", "INPATIENT", "MATERNITY", "DIAGNOSTIC". Leave
            blank if only checking a claim status.
        claim_id: AfyaPlus claim ID, e.g. "CLM-5001". Provide this to
            check a claim's status instead of (or in addition to)
            coverage.
    """
    try:
        if not service_code and not claim_id:
            return "Error: provide at least one of service_code or claim_id."

        responses: list[str] = []
        if service_code:
            responses.append(
                await call_insurance_tool(
                    "verify_insurance_coverage",
                    {"member_id": member_id, "service_code": service_code},
                )
            )
        if claim_id:
            responses.append(
                await call_insurance_tool("get_claim_status", {"claim_id": claim_id})
            )
        return "\n".join(responses)
    except Exception as error:  # noqa: BLE001 - tool boundary must never raise
        logger.exception("MCP insurance server call failed")
        return f"Error contacting insurance verification server: {error}"
