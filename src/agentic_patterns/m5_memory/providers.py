"""The course's model and embeddings, in the shapes `neo4j-agent-memory` asks for (ADR-0009).

The library calls an LLM itself (entity extraction, summaries) and embeds what it stores. Left to
its defaults it would pick its own provider and client: a call the library makes would then be a
call nobody logged, on a provider the settings did not choose. These two adapters satisfy its
`LLMProvider` / `StructuredExtractor` and `EmbeddingProvider` protocols with what every module
already uses: `get_llm()`, with the run's callbacks so `CallMeter` counts the library's calls, and
the local fastembed model of `embeddings.py`.

The library is async; the model and fastembed are called synchronously in a worker thread
(`asyncio.to_thread`), so no async client is ever created.
"""

import asyncio
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

from agentic_patterns.config import settings
from agentic_patterns.embeddings import embed_query, embed_texts, embedding_dimensions


def to_langchain(messages: Sequence[Any]) -> list[tuple[str, str]]:
    """The library's `ChatMessage`s as LangChain (role, content) pairs; a tool message, which
    the library never sends to an extractor, is passed as user text."""
    roles = {"system": "system", "user": "user", "assistant": "assistant"}
    return [(roles.get(m.role, "user"), m.content) for m in messages]


class LangChainProvider:
    """`get_llm()` behind the library's LLM protocols. Pass the run's `CallMeter` in `callbacks`
    so the library's calls are counted with the agent's."""

    def __init__(
        self, llm: BaseChatModel, callbacks: Sequence[BaseCallbackHandler] = ()
    ) -> None:
        self.llm = llm
        self.callbacks = list(callbacks)
        self.model = f"{settings.llm_provider}/{settings.llm_model}"

    def _config(self) -> dict:
        return {"callbacks": self.callbacks, "run_name": "agent_memory"}

    async def complete(self, messages, *, temperature=0.0, max_tokens=None, stop=None,
                       timeout=None):
        from neo4j_agent_memory.llm.types import Completion

        ai = await asyncio.to_thread(self.llm.invoke, to_langchain(messages), self._config())
        return Completion(content=ai.text, model=self.model)

    async def complete_structured(self, messages, response_model, *, temperature=0.0,
                                  max_retries=2, timeout=None):
        structured = self.llm.with_structured_output(response_model).with_retry(
            stop_after_attempt=max_retries + 1
        )
        return await asyncio.to_thread(structured.invoke, to_langchain(messages), self._config())


class FastEmbedProvider:
    """The course's local embedding model (ADR-0003) behind the library's embedding protocol;
    `dimensions` sizes the library's vector indexes."""

    def __init__(self) -> None:
        self.model = settings.embedding_model
        self.dimensions = embedding_dimensions()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(embed_texts, list(texts)) if texts else []

    async def embed_one(self, text: str) -> list[float]:
        return await asyncio.to_thread(embed_query, text)
