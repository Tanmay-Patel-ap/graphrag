from types import SimpleNamespace

import numpy as np
import pytest

from graphrag.llm import CachedLLM


class MockClient:
    def __init__(self, fn):
        self.calls = 0
        self.fn = fn
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        text = self.fn(kwargs["messages"], self.calls) if callable(self.fn) else self.fn
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
        )


class FakeEmbedder:
    _GROUPS = (
        ("rocket", "mars", "duplicate", "theme", "alice"),
        ("apple", "orchard", "trend", "growth", "bob"),
        ("ocean", "whale", "risk", "policy"),
    )

    def encode(self, texts, **_kwargs):
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.array(
                [1.0 if any(k in low for k in grp) else 0.05 for grp in self._GROUPS]
                + [0.2 + 0.01 * len(low)],
                dtype="float32",
            )
            rows.append(vec / np.linalg.norm(vec))
        return np.vstack(rows)


@pytest.fixture
def make_llm(tmp_path):
    def _make(fn, model="mock", log_path=None):
        client = MockClient(fn)
        llm = CachedLLM(
            "http://fake/v1", "none", model, tmp_path / "cache", client=client, log_path=log_path
        )
        return llm, client

    return _make


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
