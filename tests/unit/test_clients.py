import pytest
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from agentic_patterns.clients import build_llm
from agentic_patterns.config import Settings


def _settings(**overrides) -> Settings:
    # _env_file=None: the test must not depend on a developer's .env
    return Settings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    ("provider", "extra", "expected"),
    [
        ("openai", {"openai_api_key": "sk-test"}, ChatOpenAI),
        (
            "azure_openai",
            {
                "azure_openai_api_key": "test",
                "azure_openai_endpoint": "https://example.openai.azure.com/",
                "azure_openai_deployment": "gpt-4o",
            },
            AzureChatOpenAI,
        ),
        ("anthropic", {"anthropic_api_key": "test", "llm_model": "claude-sonnet-5-5"}, ChatAnthropic),
        ("ollama", {"llm_model": "llama3.1"}, ChatOllama),
    ],
)
def test_build_llm_returns_the_configured_provider(provider, extra, expected):
    llm = build_llm(_settings(llm_provider=provider, **extra))
    assert isinstance(llm, expected)


def test_unknown_provider_is_rejected_by_settings():
    with pytest.raises(ValueError):
        _settings(llm_provider="bedrock")
