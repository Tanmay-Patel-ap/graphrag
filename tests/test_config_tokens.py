from graphrag.config import load_config
from graphrag.tokens import decode, encode, n_tokens


def test_load_config_merge():
    cfg = load_config("configs/kaggle_7b.yaml")
    assert cfg.llm.model == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert cfg.llm.concurrency == 8
    assert cfg.chunking.size == 600
    assert cfg.leiden.backend == "igraph"


def test_tokens_roundtrip():
    text = "GraphRAG summarizes hierarchical communities."
    ids = encode(text)
    assert len(ids) == n_tokens(text)
    assert decode(ids) == text
