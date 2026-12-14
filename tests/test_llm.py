import pytest


def test_cache_hit_skips_remote(tmp_path, make_llm):
    llm, fake = make_llm('{"ok": true}', model="mock-3b", log_path=tmp_path / "calls.jsonl")
    msgs = [{"role": "user", "content": "Extract entities."}]
    assert llm.chat(msgs, json_mode=True) == '{"ok": true}'
    assert llm.chat(msgs, json_mode=True) == '{"ok": true}'
    assert fake.calls == 1
    assert llm.stats == {"calls": 1, "hits": 1, "tok_in": 20, "tok_out": 10}
    assert len((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_empty_response_not_cached(tmp_path, make_llm):
    llm, fake = make_llm("   ", model="mock-3b")
    with pytest.raises(ValueError):
        llm.chat([{"role": "user", "content": "hi"}])
    assert fake.calls == 1
    assert list((tmp_path / "cache").rglob("*.json")) == []


def test_map_preserves_order(make_llm):
    llm, _ = make_llm(lambda msgs, _c: f"ans:{msgs[-1]['content']}", model="mock-3b")
    out = llm.map([([{"role": "user", "content": str(i)}], False) for i in range(5)], workers=3)
    assert out == [f"ans:{i}" for i in range(5)]
