from types import SimpleNamespace

import pytest

from graphrag.llm import CachedLLM


class FakeClient:
    def __init__(self, reply="ok"):
        self.calls = 0
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        user_msg = kwargs["messages"][-1]["content"]
        text = self.reply(user_msg) if callable(self.reply) else self.reply
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def test_cache_hit_skips_remote(tmp_path):
    fake = FakeClient('{"ok": true}')
    llm = CachedLLM(
        base_url="http://fake/v1",
        api_key="none",
        model="mock-3b",
        cache_dir=tmp_path / "cache",
        client=fake,
        log_path=tmp_path / "calls.jsonl",
    )
    msgs = [{"role": "user", "content": "Extract entities."}]
    assert llm.chat(msgs, json_mode=True) == '{"ok": true}'
    assert llm.chat(msgs, json_mode=True) == '{"ok": true}'
    assert fake.calls == 1
    assert llm.stats == {"calls": 1, "hits": 1, "tok_in": 10, "tok_out": 5}
    assert len((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_empty_response_not_cached(tmp_path):
    fake = FakeClient("   ")
    llm = CachedLLM("http://fake/v1", "none", "mock-3b", tmp_path / "cache", client=fake)
    with pytest.raises(ValueError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert fake.calls == 1
    assert list((tmp_path / "cache").rglob("*.json")) == []


def test_map_preserves_order(tmp_path):
    fake = FakeClient(lambda msg: f"ans:{msg}")
    llm = CachedLLM("http://fake/v1", "none", "mock-3b", tmp_path / "cache", client=fake)
    out = llm.map([([{"role": "user", "content": str(i)}], False) for i in range(5)], workers=3)
    assert out == [f"ans:{i}" for i in range(5)]
