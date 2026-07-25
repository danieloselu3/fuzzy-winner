"""Integration test for the full mask -> route -> agent -> demask pipeline.

Fake agent/router runnables are injected so this runs with no network
access or API key, while still exercising the real
PrivacyMaskingPipeline and the real AfyaPlusPipeline.handle() control
flow end to end.
"""

from __future__ import annotations

from afyaplus.pipeline import AfyaPlusPipeline


class _FakeRouter:
    async def ainvoke(self, payload: dict) -> str:
        return "BILLING"


class _BrokenRouter:
    async def ainvoke(self, payload: dict) -> str:
        raise RuntimeError("router unavailable")


class _FakeAgent:
    def __init__(self) -> None:
        self.received_inputs: list[str] = []

    async def ainvoke(self, payload: dict, config: dict | None = None) -> dict:
        self.received_inputs.append(payload["input"])
        masked_input = payload["input"]
        # Echo the masked input back, proving the agent never saw raw PII.
        return {"output": f"Thanks, we will follow up regarding: {masked_input}"}


async def test_pipeline_masks_pii_before_reaching_agent_and_demasks_after() -> None:
    fake_agent = _FakeAgent()
    pipeline = AfyaPlusPipeline(agent=fake_agent, router=_FakeRouter())

    raw_text = "Call me on 0712345678 about my claim status."
    result = await pipeline.handle(raw_text, session_id="test-session")

    assert "0712345678" not in fake_agent.received_inputs[0]
    assert "[MASKED_PHONE_1]" in fake_agent.received_inputs[0]

    assert "0712345678" in result.final_text
    assert "[MASKED_PHONE_1]" not in result.final_text
    assert result.route == "BILLING"
    assert result.pii_detected is True


async def test_pipeline_router_failure_falls_back_to_general() -> None:
    fake_agent = _FakeAgent()
    pipeline = AfyaPlusPipeline(agent=fake_agent, router=_BrokenRouter())

    result = await pipeline.handle(
        "How do I book an appointment?", session_id="test-session-2"
    )

    assert result.route == "GENERAL"
    assert "book an appointment" in result.final_text


async def test_pipeline_handles_text_with_no_pii(monkeypatch) -> None:
    fake_agent = _FakeAgent()
    pipeline = AfyaPlusPipeline(agent=fake_agent, router=_FakeRouter())

    result = await pipeline.handle("What are the outpatient coverage limits?", session_id="s3")

    assert result.pii_detected is False
    assert "[MASKED_" not in fake_agent.received_inputs[0]


class _EchoesHistoryAgent:
    """Simulates an agent that repeats a masked token from earlier chat
    history back in its reply on a *later* turn whose own raw input has
    no PII - the exact shape of the multi-turn de-masking bug this
    regression test guards against.
    """

    async def ainvoke(self, payload: dict, config: dict | None = None) -> dict:
        if "phone" in payload["input"].lower():
            return {"output": "You gave us [MASKED_PHONE_1]."}
        return {"output": f"Noted: {payload['input']}"}


async def test_pipeline_demasks_a_token_first_introduced_in_an_earlier_turn() -> None:
    agent = _EchoesHistoryAgent()
    pipeline = AfyaPlusPipeline(agent=agent, router=_FakeRouter())
    session_id = "cross-turn-session"

    turn1 = await pipeline.handle("Call me on 0712345678.", session_id=session_id)
    assert "0712345678" in turn1.final_text

    # Turn 2's raw text carries no PII itself; the token only exists
    # because the agent echoed it from turn 1's chat history.
    turn2 = await pipeline.handle("What phone number did I give you?", session_id=session_id)
    assert "0712345678" in turn2.final_text
    assert "[MASKED_PHONE_1]" not in turn2.final_text
    assert turn2.pii_detected is False
