"""Unit tests for the privacy-masking middleware.

These run with no network access and no API key: masking is pure regex
logic, which is exactly why it is tested in isolation here rather than
only exercised end-to-end.
"""

from __future__ import annotations

import pytest

from afyaplus.privacy.masking import PrivacyMaskingPipeline

KENYAN_PHONE_FORMATS = [
    "0712345678",
    "0112345678",
    "+254712345678",
    "254712345678",
    "0712 345 678",
    "0712-345-678",
    "+254 712 345 678",
    "+254-112-345-678",
]


@pytest.fixture
def pipeline() -> PrivacyMaskingPipeline:
    return PrivacyMaskingPipeline()


@pytest.mark.parametrize("phone", KENYAN_PHONE_FORMATS)
def test_masks_kenyan_phone_number_formats(pipeline: PrivacyMaskingPipeline, phone: str) -> None:
    raw = f"Please call me on {phone} about my claim."
    result = pipeline.mask(raw)

    assert phone not in result.masked_text
    assert "[MASKED_PHONE_1]" in result.masked_text
    assert result.vault["[MASKED_PHONE_1]"] == phone
    assert result.pii_detected is True


def test_masks_email_address(pipeline: PrivacyMaskingPipeline) -> None:
    raw = "Reach me at achieng.otieno@example.com for follow-up."
    result = pipeline.mask(raw)

    assert "achieng.otieno@example.com" not in result.masked_text
    assert "[MASKED_EMAIL_1]" in result.masked_text
    assert result.vault["[MASKED_EMAIL_1]"] == "achieng.otieno@example.com"


def test_masks_multiple_distinct_items_with_incrementing_tokens(
    pipeline: PrivacyMaskingPipeline,
) -> None:
    raw = (
        "My name is David. Call 0712345678 or 0798765432, "
        "or email david@example.com."
    )
    result = pipeline.mask(raw)

    assert "[MASKED_PHONE_1]" in result.masked_text
    assert "[MASKED_PHONE_2]" in result.masked_text
    assert "[MASKED_EMAIL_1]" in result.masked_text
    assert result.vault["[MASKED_PHONE_1]"] == "0712345678"
    assert result.vault["[MASKED_PHONE_2]"] == "0798765432"
    assert result.vault["[MASKED_EMAIL_1]"] == "david@example.com"


def test_repeated_value_reuses_same_token(pipeline: PrivacyMaskingPipeline) -> None:
    raw = "Call 0712345678. If no answer, still call 0712345678 again."
    result = pipeline.mask(raw)

    assert result.masked_text.count("[MASKED_PHONE_1]") == 2
    assert "[MASKED_PHONE_2]" not in result.masked_text


def test_demask_reinjects_original_values(pipeline: PrivacyMaskingPipeline) -> None:
    raw = "Contact 0712345678 or david@example.com."
    result = pipeline.mask(raw)

    model_reply = (
        f"We will contact you at {list(result.vault.keys())[0]} "
        f"and confirm via {list(result.vault.keys())[1]}."
    )
    final = pipeline.demask(model_reply, result.vault)

    assert "0712345678" in final
    assert "david@example.com" in final
    assert "[MASKED_" not in final


def test_mask_reuses_token_from_existing_vault_across_turns(
    pipeline: PrivacyMaskingPipeline,
) -> None:
    """A value masked in an earlier turn must keep its token in a later
    turn, and a later turn's demask must still resolve a token that was
    only introduced in an earlier turn (e.g. echoed back from chat
    history) - this is what makes multi-turn memory safe to de-mask.
    """
    turn1 = pipeline.mask("Call me on 0712345678.")
    assert turn1.vault == {"[MASKED_PHONE_1]": "0712345678"}

    # Turn 2's raw text has no PII of its own, but the model's own prior
    # reply (now in chat history) might repeat the turn-1 token verbatim.
    turn2 = pipeline.mask("What number did I give you?", existing_vault=turn1.vault)
    assert turn2.vault == turn1.vault

    simulated_agent_reply = "You gave us [MASKED_PHONE_1]."
    final = pipeline.demask(simulated_agent_reply, turn2.vault)
    assert final == "You gave us 0712345678."


def test_mask_continues_numbering_for_new_value_in_later_turn(
    pipeline: PrivacyMaskingPipeline,
) -> None:
    turn1 = pipeline.mask("Call 0712345678.")
    turn2 = pipeline.mask("Also try 0798765432.", existing_vault=turn1.vault)

    assert turn2.vault["[MASKED_PHONE_1]"] == "0712345678"
    assert turn2.vault["[MASKED_PHONE_2]"] == "0798765432"


def test_text_without_pii_is_left_untouched(pipeline: PrivacyMaskingPipeline) -> None:
    raw = "I have had a headache and mild fever since yesterday."
    result = pipeline.mask(raw)

    assert result.masked_text == raw
    assert result.pii_detected is False


def test_short_non_kenyan_digit_sequence_is_not_masked(pipeline: PrivacyMaskingPipeline) -> None:
    raw = "My claim reference number is 12345."
    result = pipeline.mask(raw)

    assert result.masked_text == raw
    assert result.pii_detected is False
