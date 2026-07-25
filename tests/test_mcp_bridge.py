"""End-to-end test of the MCP bridge against the real insurance MCP server.

No LLM/API key involved: this spins up the actual FastMCP server as a
subprocess over stdio and drives it through the LangChain-wrapped tool,
proving the MCP discovery-and-call path works, independent of the agent.
"""

from __future__ import annotations

import pytest

from afyaplus.tools.mcp_bridge import verify_insurance_and_claims


@pytest.mark.asyncio
async def test_verify_coverage_for_active_gold_member() -> None:
    result = await verify_insurance_and_claims.ainvoke(
        {"member_id": "AP-100234", "service_code": "DIAGNOSTIC"}
    )
    assert "COVERED for DIAGNOSTIC" in result
    assert "NOT covered" not in result


@pytest.mark.asyncio
async def test_verify_coverage_for_bronze_member_uncovered_service() -> None:
    result = await verify_insurance_and_claims.ainvoke(
        {"member_id": "AP-100901", "service_code": "INPATIENT"}
    )
    assert "lapsed policy" in result or "NOT covered" in result or "not covered" in result.lower()


@pytest.mark.asyncio
async def test_claim_status_lookup() -> None:
    result = await verify_insurance_and_claims.ainvoke({"member_id": "", "claim_id": "CLM-5002"})
    assert "Under Review" in result


@pytest.mark.asyncio
async def test_unknown_member_returns_clean_message() -> None:
    result = await verify_insurance_and_claims.ainvoke(
        {"member_id": "AP-999999", "service_code": "OUTPATIENT"}
    )
    assert "No member record found" in result


@pytest.mark.asyncio
async def test_missing_arguments_returns_error_without_raising() -> None:
    result = await verify_insurance_and_claims.ainvoke({"member_id": "AP-100234"})
    assert result.startswith("Error")
