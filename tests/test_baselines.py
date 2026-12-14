import json

import pandas as pd

from graphrag.config import load_config
from graphrag.query.text_summ import text_summ_search
from graphrag.query.vector_rag import embed_chunks, vector_search


def test_embed_and_vector_search_budget(tmp_path, make_llm, fake_embedder):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame(
        [
            {"chunk_id": "d0__c0000", "doc_id": "d0", "text": "Rocket propulsion to Mars " * 8},
            {"chunk_id": "d1__c0000", "doc_id": "d1", "text": "Apple orchard harvest " * 8},
            {"chunk_id": "d2__c0000", "doc_id": "d2", "text": "Ocean whale migration " * 8},
        ]
    ).to_parquet(run_dir / "text_units.parquet", index=False)

    seen_prompts = []
    llm, _ = make_llm(
        lambda msgs, _c: (
            seen_prompts.append(msgs[-1]["content"])
            or "Rockets enable Mars travel [Data: Sources (d0__c0000)]."
        )
    )
    cfg = load_config()
    cfg.query.context_tokens = 90  # 0.9 * 90 = 81 -> fits 1-2 chunks, not all 3

    idx, vecs = embed_chunks(run_dir, cfg, embedder=fake_embedder)
    assert idx.ntotal == 3 and vecs.shape == (3, 4)
    assert (run_dir / "chunks.faiss").exists() and (run_dir / "embed.done").exists()

    res = vector_search("How do rockets reach Mars?", run_dir, llm, cfg, embedder=fake_embedder)
    assert res["mode"] == "ss" and 1 <= res["n_chunks"] < 3
    assert res["ctx_tokens"] <= int(cfg.query.context_tokens * 0.9)
    assert "d0__c0000" in seen_prompts[0]


def test_text_summ_search_map_filter_reduce(make_llm):
    units = [
        {"chunk_id": "c0", "text": "Alpha news topic " * 30},
        {"chunk_id": "c1", "text": "Beta finance report " * 30},
    ]
    reduce_inputs = []

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "Analyst answers" in txt:
            reduce_inputs.append(txt)
            return "Beta summary [Data: Sources (c1)]."
        if "Alpha" in txt:
            return json.dumps({"answer": "Irrelevant.", "score": 0})
        return json.dumps({"answer": "Beta key finding [Data: Sources (c1)].", "score": 88})

    llm, _ = make_llm(handler)
    cfg = load_config()
    cfg.query.context_tokens = 110

    res = text_summ_search("What about finance?", units, llm, cfg)
    assert (res["mode"], res["n_chunks"], res["n_map_calls"], res["n_kept"]) == ("ts", 2, 2, 1)
    assert "Beta key finding" in reduce_inputs[0] and "Beta summary" in res["answer"]
