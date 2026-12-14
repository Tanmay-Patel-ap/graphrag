from graphrag.config import load_config
from graphrag.tokens import decode, encode, n_tokens


def test_load_config_merge(tmp_path, monkeypatch):
    cfg = load_config("configs/kaggle_7b.yaml")
    assert cfg.llm.model == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert cfg.llm.concurrency == 8
    assert cfg.chunking.size == 600
    assert cfg.leiden.backend == "igraph"

    monkeypatch.setenv("GRAPHRAG_TEST_KEY", "secret-123")
    p = tmp_path / "env.yaml"
    p.write_text("llm:\n  api_key: ${GRAPHRAG_TEST_KEY}\n", encoding="utf-8")
    assert load_config(p).llm.api_key == "secret-123"


def test_tokens_roundtrip():
    text = "GraphRAG summarizes hierarchical communities."
    ids = encode(text)
    assert len(ids) == n_tokens(text)
    assert decode(ids) == text
