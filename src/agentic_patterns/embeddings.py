"""Local embeddings and token counting (ADR-0003): `fastembed` ONNX, `BAAI/bge-small-en-v1.5` by
default (384 dimensions, 512-token input limit). No API key, the same for every LLM provider.

The model is downloaded once into `<DATA_DIR>/models`. The tokenizer is the model's own, so chunk
sizes are counted in the tokens the model will actually see.
"""

from collections.abc import Sequence
from functools import lru_cache

from fastembed import TextEmbedding
from tokenizers import Tokenizer

from agentic_patterns.config import settings


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(settings.embedding_model, cache_dir=str(settings.data_dir / "models"))


@lru_cache(maxsize=1)
def get_tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained(settings.embedding_model)


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False).ids)


def embedding_dimensions() -> int:
    """Read from the model's description, so the vector index is never sized by hand."""
    for model in TextEmbedding.list_supported_models():
        if model["model"] == settings.embedding_model:
            return int(model["dim"])
    return len(embed_query("dimension probe"))


def embed_texts(texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
    return [v.tolist() for v in get_embedder().embed(list(texts), batch_size=batch_size)]


def embed_query(text: str) -> list[float]:
    return next(iter(get_embedder().query_embed(text))).tolist()
