"""Token helpers built on tiktoken cl100k_base."""

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _enc() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def encode(text: str) -> list[int]:
    return _enc().encode(text)


def decode(ids: list[int]) -> str:
    return _enc().decode(ids)


def n_tokens(text: str) -> int:
    return len(encode(text))
