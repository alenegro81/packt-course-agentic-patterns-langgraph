"""Count what a run costs: chat-model calls and their input tokens, as the provider reports them.

A callback handler, passed in the run config, so no node changes to be measured:

    meter = CallMeter()
    app.invoke(inputs, config={"callbacks": [meter]})
    meter.summary()   # {"llm_calls": 5, "max_input_tokens": 9120, "total_input_tokens": 28411}

The config reaches every model call made inside a node, structured output included.
"""

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class CallMeter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.input_tokens: list[int] = []  # one entry per model call, in order

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        generation = response.generations[0][0] if response.generations else None
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        self.input_tokens.append(usage.get("input_tokens", 0))

    def summary(self) -> dict[str, int]:
        """Model calls, the largest input of one call (the context size) and the total input."""
        return {
            "llm_calls": len(self.input_tokens),
            "max_input_tokens": max(self.input_tokens, default=0),
            "total_input_tokens": sum(self.input_tokens),
        }
