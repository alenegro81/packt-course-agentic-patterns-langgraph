"""Course settings, read from `.env`. Import `settings` from here; never read `os.environ`
directly in course code."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LlmProvider = Literal["openai", "azure_openai", "anthropic", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: LlmProvider = "openai"
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.0

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    azure_openai_api_key: SecretStr | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-08-01-preview"
    azure_openai_deployment: str | None = None

    ollama_base_url: str = "http://localhost:11434"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("neo4j")
    neo4j_database: str = "neo4j"

    # SEC EDGAR
    edgar_user_agent: str = ""
    edgar_requests_per_second: float = 5.0

    data_dir: Path = Path("data")


settings = Settings()
