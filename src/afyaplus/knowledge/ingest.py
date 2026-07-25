"""LlamaIndex knowledge ingestion pipeline: the grounded knowledge vault.

Run once, or whenever ``knowledge_manual/`` changes, via
``scripts/build_index.py``. Loads the source guideline documents, splits
them into sentence-bounded chunks, embeds each chunk, and stores the
vectors in a local, persistent Chroma collection. Subsequent process
starts load the existing collection instead of re-embedding every file on
every run, which is what makes this "efficient local vector storage"
rather than an in-memory store rebuilt on every boot.
"""

from __future__ import annotations

import logging

import chromadb
from llama_index.core import Settings as LlamaSettings
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

from afyaplus.config import settings

logger = logging.getLogger(__name__)

# AfyaPlus policy documents are dense and clause-heavy (numbered sections,
# monetary thresholds, day counts). The course's baseline 256/30 setting
# regularly split a single numbered clause mid-sentence, which cost the
# clause's context on retrieval. 512/64 keeps a whole clause together in
# one chunk in practice on these documents, while the 64-token overlap
# still lets a clause that straddles a boundary be found from either
# neighboring chunk. See README.md "Token & Chunking Strategy" for the
# side-by-side comparison this was chosen from.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def _configure_llama_index() -> None:
    """Point LlamaIndex's global Settings at the configured OpenAI models.

    Without this, LlamaIndex silently falls back to its own default model
    choices, which would make embeddings and generation drift out of sync
    with the rest of the system's configured model.
    """
    api_key = settings.require_api_key()
    LlamaSettings.embed_model = OpenAIEmbedding(
        model=settings.afyaplus_embedding_model, api_key=api_key
    )
    LlamaSettings.llm = LlamaOpenAI(
        model=settings.afyaplus_model, api_key=api_key, temperature=0.0
    )


def _get_chroma_collection():
    client = chromadb.PersistentClient(path=str(settings.storage_dir))
    return client.get_or_create_collection(settings.afyaplus_collection_name)


def get_vault_chunk_count() -> int:
    """Number of chunks currently persisted in the knowledge vault."""
    return _get_chroma_collection().count()


def build_or_load_index(force_rebuild: bool = False) -> VectorStoreIndex:
    """Return a queryable index, reusing the persisted store when possible.

    Args:
        force_rebuild: Re-ingest ``knowledge_manual/`` even if a populated
            collection already exists. Use after editing the source
            documents.
    """
    _configure_llama_index()
    client = chromadb.PersistentClient(path=str(settings.storage_dir))

    if force_rebuild:
        try:
            client.delete_collection(settings.afyaplus_collection_name)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass

    collection = client.get_or_create_collection(settings.afyaplus_collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if collection.count() > 0:
        logger.info(
            "Loading existing knowledge vault (%d chunks) from %s",
            collection.count(),
            settings.storage_dir,
        )
        return VectorStoreIndex.from_vector_store(
            vector_store, storage_context=storage_context
        )

    if not settings.knowledge_dir.exists():
        raise FileNotFoundError(
            f"Knowledge manual directory not found: {settings.knowledge_dir}"
        )

    logger.info("Ingesting knowledge manual from %s", settings.knowledge_dir)
    documents = SimpleDirectoryReader(str(settings.knowledge_dir)).load_data()
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info(
        "Generated %d chunks from %d source documents", len(nodes), len(documents)
    )

    return VectorStoreIndex(nodes, storage_context=storage_context)
