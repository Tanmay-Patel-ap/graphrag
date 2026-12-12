import pytest

from graphrag.chunking import chunk_corpus, chunk_text, ingest_corpus
from graphrag.tokens import encode, n_tokens


def _words(n: int) -> str:
    # Single-token ASCII words ensure stable BPE boundaries on re-encode.
    return " ".join(f"w{i}" for i in range(n))


def test_chunk_empty_and_exact():
    assert chunk_text("   \n ", size=10, overlap=2) == []
    text = _words(5)
    size = n_tokens(text)
    chunks = chunk_text(text, size=size, overlap=2)
    assert len(chunks) == 1
    assert chunks[0]["n_tokens"] == size


def test_chunk_overlap_preserved():
    text = _words(12)
    size = n_tokens(_words(6))
    overlap = 4
    chunks = chunk_text(text, size=size, overlap=overlap)
    assert len(chunks) >= 2
    c0, c1 = encode(chunks[0]["text"]), encode(chunks[1]["text"])
    assert c0[-overlap:] == c1[:overlap]


def test_chunk_invalid_window():
    with pytest.raises(ValueError):
        chunk_text("hello", size=5, overlap=5)


def test_ingest_and_chunk_parquet(tmp_path):
    corpus_dir = tmp_path / "raw"
    corpus_dir.mkdir()
    (corpus_dir / "doc1.txt").write_text("First document about graphs. " * 20, encoding="utf-8")
    (corpus_dir / "doc2.md").write_text("Second document about Leiden. " * 20, encoding="utf-8")

    run_dir = tmp_path / "run"
    docs = ingest_corpus(corpus_dir, run_dir)
    units = chunk_corpus(run_dir, size=30, overlap=5)

    assert len(docs) == 2
    assert (run_dir / "ingest.done").exists()
    assert len(units) >= 2
    assert (run_dir / "chunk.done").exists()
