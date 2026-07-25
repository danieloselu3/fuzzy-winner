"""Centralised runtime configuration for the AfyaPlus agent system.

All tunables (model names, storage paths, retrieval depth) are read once
from the environment here, so the rest of the codebase never touches
``os.environ`` directly. This keeps token/cost knobs (model choice,
retrieval top-k) auditable in one place.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-backed application settings.

    Values are loaded from ``.env`` (via python-dotenv, invoked by
    pydantic-settings) with sane local-dev defaults for everything except
    the API key, which has no safe default.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_prefix="",
        extra="ignore",
    )

    openai_api_key: str = ""

    afyaplus_model: str = "gpt-4o-mini"
    afyaplus_embedding_model: str = "text-embedding-3-small"

    afyaplus_knowledge_dir: str = "knowledge_manual"
    afyaplus_storage_dir: str = "storage"
    afyaplus_collection_name: str = "afyaplus_compliance_vault"
    afyaplus_retrieval_top_k: int = 3

    @property
    def knowledge_dir(self) -> Path:
        return (PROJECT_ROOT / self.afyaplus_knowledge_dir).resolve()

    @property
    def storage_dir(self) -> Path:
        return (PROJECT_ROOT / self.afyaplus_storage_dir).resolve()

    def require_api_key(self) -> str:
        """Fail fast with a clear message instead of a cryptic SDK error."""
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.openai_api_key


settings = Settings()
