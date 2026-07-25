"""Stateful, per-session conversation memory for the orchestration agent."""

from __future__ import annotations

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory


class InMemorySessionStore:
    """Keeps one ``ChatMessageHistory`` per ``session_id`` for the process lifetime.

    This is the backing store handed to ``RunnableWithMessageHistory``. A
    production deployment would swap this for a persistent store (Redis,
    a database-backed history); only ``get_history``'s signature matters
    to the caller, so that swap never touches ``orchestrator.py``.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, BaseChatMessageHistory] = {}

    def get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self._sessions:
            self._sessions[session_id] = ChatMessageHistory()
        return self._sessions[session_id]

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


session_store = InMemorySessionStore()
