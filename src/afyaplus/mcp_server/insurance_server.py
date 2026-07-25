"""AfyaPlus insurance verification MCP server.

Exposes two tools over the Model Context Protocol (stdio transport):
``verify_insurance_coverage`` and ``get_claim_status``. This stands in
for a real-time membership/claims system that lives outside the
LangChain process; the MCP server is the standardised boundary between
the reasoning agent and that external system, discoverable and callable
by any compliant MCP client without bespoke integration code.

Run directly for manual testing:
    python -m afyaplus.mcp_server.insurance_server
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

server = FastMCP("afyaplus-insurance")

# Mocked membership and claims records standing in for AfyaPlus's core
# insurance system of record.
_MEMBER_DB: dict[str, dict[str, str]] = {
    "AP-100234": {"name": "Achieng Otieno", "tier": "Gold", "status": "active"},
    "AP-100455": {"name": "David Mwangi", "tier": "Silver", "status": "active"},
    "AP-100901": {"name": "Fatuma Hassan", "tier": "Bronze", "status": "lapsed"},
}

_COVERED_SERVICE_CODES: dict[str, set[str]] = {
    "Gold": {"OUTPATIENT", "INPATIENT", "MATERNITY", "DIAGNOSTIC"},
    "Silver": {"OUTPATIENT", "INPATIENT", "MATERNITY"},
    "Bronze": {"OUTPATIENT"},
}

_CLAIM_DB: dict[str, dict[str, str]] = {
    "CLM-5001": {"member_id": "AP-100234", "status": "Approved", "amount_kes": "45000"},
    "CLM-5002": {"member_id": "AP-100455", "status": "Under Review", "amount_kes": "120000"},
    "CLM-5003": {"member_id": "AP-100901", "status": "Denied", "amount_kes": "8000"},
}


@server.tool()
def verify_insurance_coverage(member_id: str, service_code: str) -> str:
    """Verifies whether an AfyaPlus member's active policy covers a given
    service category (e.g. OUTPATIENT, INPATIENT, MATERNITY, DIAGNOSTIC).

    Args:
        member_id: AfyaPlus member ID, e.g. "AP-100234".
        service_code: Service category to check, e.g. "OUTPATIENT".
    """
    member = _MEMBER_DB.get(member_id.strip().upper())
    if member is None:
        return f"No member record found for ID '{member_id}'."
    if member["status"] != "active":
        return f"Member {member_id} ({member['name']}) has a {member['status']} policy - not covered."

    tier = member["tier"]
    covered_codes = _COVERED_SERVICE_CODES.get(tier, set())
    code = service_code.strip().upper()
    if code in covered_codes:
        return f"Member {member_id} ({member['name']}, {tier} tier) is COVERED for {code}."
    return f"Member {member_id} ({member['name']}, {tier} tier) is NOT covered for {code}."


@server.tool()
def get_claim_status(claim_id: str) -> str:
    """Retrieves the current status and amount of an AfyaPlus insurance claim.

    Args:
        claim_id: AfyaPlus claim ID, e.g. "CLM-5001".
    """
    claim = _CLAIM_DB.get(claim_id.strip().upper())
    if claim is None:
        return f"No claim record found for ID '{claim_id}'."
    return (
        f"Claim {claim_id}: status={claim['status']}, "
        f"amount=KES {claim['amount_kes']}, member={claim['member_id']}."
    )


if __name__ == "__main__":
    # FastMCP serves the registered tools over stdio for any MCP client to discover.
    server.run()
