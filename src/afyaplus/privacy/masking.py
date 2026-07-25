"""Privacy-masking middleware: the first stage of the AfyaPlus pipeline.

Detects Kenyan PII (mobile phone numbers, email addresses) in raw patient
input and swaps each occurrence for a stable placeholder token *before*
anything is sent to an LLM. The mapping from token back to real value (the
"vault") never leaves the local process, satisfying the data-minimisation
principle of the Kenya Data Protection Act, 2019: a third-party model
provider only ever sees anonymised text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from re import Match, Pattern

# Kenyan mobile numbers: local (07xx/01xx, 10 digits), or with a 254
# country code (with or without a leading '+'). Separators (space, dash,
# dot) are tolerated between the 3-3-3 digit groups and after the prefix,
# since real-world input rarely arrives in one canonical shape. Lookaround
# guards stop the match from bleeding into a longer surrounding digit run.
PHONE_PATTERN: Pattern[str] = re.compile(
    r"(?<!\d)(?:\+254|254|0)[-.\s]?[17]\d{2}[-.\s]?\d{3}[-.\s]?\d{3}(?!\d)"
)

# Standard email address syntax.
EMAIL_PATTERN: Pattern[str] = re.compile(
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
)


@dataclass(frozen=True)
class MaskingResult:
    """Outcome of a masking pass: the safe-to-transmit text and its vault."""

    masked_text: str
    vault: dict[str, str] = field(default_factory=dict)

    @property
    def pii_detected(self) -> bool:
        return bool(self.vault)


class PrivacyMaskingPipeline:
    """Reversibly tokenizes Kenyan phone numbers and emails in free text.

    Use :meth:`mask` on every raw inbound message before it reaches a
    prompt or a model, and :meth:`demask` on the model's final output
    using the vault produced by the matching ``mask`` call, so the user
    sees their own real contact details in the response.
    """

    def __init__(self) -> None:
        self._phone_pattern = PHONE_PATTERN
        self._email_pattern = EMAIL_PATTERN

    def mask(
        self, raw_text: str, existing_vault: dict[str, str] | None = None
    ) -> MaskingResult:
        """Replace every phone number and email in ``raw_text`` with a token.

        Emails are masked before phone numbers so that any digit sequence
        living inside an email's local part or domain cannot be
        mis-captured by the phone pattern once the address is tokenized.
        The same original value always maps to the same token, so repeated
        mentions stay consistent for the model.

        Pass ``existing_vault`` (the vault accumulated so far in a
        multi-turn session) so a value already masked in an earlier turn
        keeps its original token instead of being renumbered, and so a
        token the model repeats back from its own chat history (which it
        never re-masks, since it only ever saw the token) remains
        de-maskable later: the returned vault is the merge of
        ``existing_vault`` with anything newly masked in this call, ready
        to be used for :meth:`demask` regardless of which turn a token
        first appeared in.
        """
        vault: dict[str, str] = dict(existing_vault or {})
        masked_text = self._mask_pattern(raw_text, self._email_pattern, "EMAIL", vault)
        masked_text = self._mask_pattern(masked_text, self._phone_pattern, "PHONE", vault)
        return MaskingResult(masked_text=masked_text, vault=vault)

    def demask(self, text: str, vault: dict[str, str]) -> str:
        """Re-inject original values for every token present in ``vault``."""
        demasked_text = text
        for token, original_value in vault.items():
            demasked_text = demasked_text.replace(token, original_value)
        return demasked_text

    @staticmethod
    def _mask_pattern(
        text: str, pattern: Pattern[str], label: str, vault: dict[str, str]
    ) -> str:
        # Seed from whatever this label already has in `vault` (carried over
        # from earlier turns) so a repeated value reuses its existing token
        # and new values continue the numbering rather than restarting at 1.
        token_prefix = f"[MASKED_{label}_"
        value_to_token: dict[str, str] = {
            value: token for token, value in vault.items() if token.startswith(token_prefix)
        }
        next_index = len(value_to_token) + 1

        def _replace(match: Match[str]) -> str:
            nonlocal next_index
            value = match.group(0)
            token = value_to_token.get(value)
            if token is None:
                token = f"{token_prefix}{next_index}]"
                next_index += 1
                value_to_token[value] = token
                vault[token] = value
            return token

        return pattern.sub(_replace, text)
