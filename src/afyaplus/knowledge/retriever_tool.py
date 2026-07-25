"""Bridges the LlamaIndex knowledge vault into the LangChain tool space.

This is the "hybrid framework" seam: LlamaIndex owns deep, node-level
document retrieval; LangChain owns agent orchestration. Wrapping the
LlamaIndex query engine as a single ``@tool`` is what lets the
tool-calling agent reach for grounded retrieval only when a question
actually needs it.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from afyaplus.config import settings
from afyaplus.knowledge.ingest import build_or_load_index

logger = logging.getLogger(__name__)

_query_engine = None


def _get_query_engine():
    """Lazily build (or load) the index and compile a query engine once.

    Deferred until first use so importing this module never requires an
    API key or a populated vector store - only actually calling the tool
    does.
    """
    global _query_engine
    if _query_engine is None:
        index = build_or_load_index()
        _query_engine = index.as_query_engine(
            similarity_top_k=settings.afyaplus_retrieval_top_k,
            response_mode="compact",
        )
    return _query_engine


def reset_query_engine_cache() -> None:
    """Drop the cached query engine, forcing a rebuild on next use.

    Primarily for tests and for CLI workflows that rebuild the index
    mid-process (after ``--rebuild``).
    """
    global _query_engine
    _query_engine = None


@tool
def query_compliance_knowledge_vault(user_search_query: str) -> str:
    """Queries the AfyaPlus grounded knowledge vault of insurance, clinical
    triage, and operational compliance guidelines.

    Use this tool whenever the user asks about coverage tiers, claim
    submission or reimbursement timelines, pre-authorization rules,
    co-payments, triage urgency categories, escalation rules, data
    privacy or retention policy, or financial sign-off thresholds. Do
    NOT use this tool for arithmetic (use the clinical math tools
    instead) or for real-time member/claim status lookups (use the
    insurance verification tool instead). If the answer is not present
    in the retrieved context, say so rather than guessing.
    """
    try:
        engine = _get_query_engine()
        response = engine.query(user_search_query)
        source_nodes = getattr(response, "source_nodes", None) or []
        source_files = sorted(
            {
                node.metadata.get("file_name", "unknown")
                for node in source_nodes
                if getattr(node, "metadata", None)
            }
        )
        citation = f" (Source: {', '.join(source_files)})" if source_files else ""
        return f"{response}{citation}"
    except Exception as error:  # noqa: BLE001 - tool boundary must never raise
        logger.exception("Knowledge vault query failed")
        return f"Error retrieving from knowledge vault: {error}"
