"""Vector RAG semantic search baseline (SS) using BGE embeddings and FAISS."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import faiss
import numpy as np
import pandas as pd

from graphrag.config import load_prompt, write_done
from graphrag.llm import CachedLLM
from graphrag.tokens import n_tokens


def load_embedder(cfg: SimpleNamespace) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(cfg.embedding.model, device=cfg.embedding.device)


def encode_texts(embedder: Any, texts: list[str], batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")
    vecs = embedder.encode(
        texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False
    )
    return np.asarray(vecs, dtype="float32")


def embed_chunks(
    run_dir: Path, cfg: SimpleNamespace, embedder: Any = None
) -> tuple[faiss.IndexFlatIP, np.ndarray]:
    units = pd.read_parquet(run_dir / "text_units.parquet")
    model = embedder or load_embedder(cfg)
    vecs = encode_texts(model, units["text"].tolist(), batch_size=cfg.embedding.batch_size)
    if vecs.shape[0] == 0:
        raise ValueError(f"No chunks to embed in {run_dir / 'text_units.parquet'}")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(run_dir / "chunks.faiss"))
    np.save(run_dir / "embeddings_chunks.npy", vecs)
    write_done(run_dir, "embed", n_chunks=len(units), dim=int(vecs.shape[1]))
    return index, vecs


def vector_search(
    question: str,
    run_dir: Path,
    llm: CachedLLM,
    cfg: SimpleNamespace,
    embedder: Any = None,
    fmt: str = "multiple paragraphs",
) -> dict:
    units = pd.read_parquet(run_dir / "text_units.parquet").to_dict("records")
    if not units:
        return {
            "answer": "No text chunks available.",
            "mode": "ss",
            "n_chunks": 0,
            "ctx_tokens": 0,
            "llm": llm.stats,
        }

    model = embedder or load_embedder(cfg)
    index_path = run_dir / "chunks.faiss"
    index = (
        faiss.read_index(str(index_path))
        if index_path.exists()
        else embed_chunks(run_dir, cfg, embedder=model)[0]
    )

    qv = encode_texts(model, [f"{cfg.embedding.query_prefix}{question}"], batch_size=1)
    _, ids = index.search(qv, min(cfg.query.ss_top_k, len(units)))

    budget = int(cfg.query.context_tokens * 0.9)
    ctx, used = [], 0
    for idx in ids[0]:
        if idx < 0:
            continue
        row = units[int(idx)]
        block = f"[Source {row['chunk_id']}]\n{row['text']}"
        cost = n_tokens(block)
        if ctx and used + cost > budget:
            break
        ctx.append(block)
        used += cost

    ver = cfg.extraction.prompt_version
    prompt = load_prompt(f"ss_{ver}.txt").format(
        question=question, fmt=fmt, context="\n\n".join(ctx)
    )
    ans = llm.chat(
        [{"role": "user", "content": prompt}], json_mode=False, prompt_version=ver
    ).strip()
    return {"answer": ans, "mode": "ss", "n_chunks": len(ctx), "ctx_tokens": used, "llm": llm.stats}
