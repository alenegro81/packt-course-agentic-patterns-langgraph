"""Cached factories for the chat model and the Neo4j driver, and `run_query` for Cypher.

The provider is a setting (`LLM_PROVIDER`), never a choice made in pattern code: every module
asks for `get_llm()` and works with whichever chat model comes back. Provider packages are
imported lazily, so a learner only needs credentials for the provider they use."""

from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from neo4j import Driver, GraphDatabase

from agentic_patterns.config import Settings, settings


def _secret(value) -> str | None:
    return value.get_secret_value() if value is not None else None


def build_llm(cfg: Settings) -> BaseChatModel:
    """Build the chat model `cfg` describes. Separate from `get_llm` so tests can pass their own
    settings without touching the cache."""
    if cfg.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg.llm_model, temperature=cfg.llm_temperature, api_key=_secret(cfg.openai_api_key)
        )
    if cfg.llm_provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=cfg.azure_openai_deployment,
            azure_endpoint=cfg.azure_openai_endpoint,
            api_key=_secret(cfg.azure_openai_api_key),
            api_version=cfg.azure_openai_api_version,
            temperature=cfg.llm_temperature,
        )
    if cfg.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=cfg.llm_model,
            temperature=cfg.llm_temperature,
            api_key=_secret(cfg.anthropic_api_key),
        )
    if cfg.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.llm_model, temperature=cfg.llm_temperature, base_url=cfg.ollama_base_url
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {cfg.llm_provider!r}")


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    return build_llm(settings)


@lru_cache(maxsize=1)
def get_driver() -> Driver:
    return GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_username, _secret(settings.neo4j_password))
    )


def run_query(cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run `cypher` on the course database (`NEO4J_DATABASE`) and return the rows as dicts."""
    records, _, _ = get_driver().execute_query(
        cypher, params or {}, database_=settings.neo4j_database
    )
    return [record.data() for record in records]
