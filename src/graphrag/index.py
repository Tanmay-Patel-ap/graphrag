"""End-to-end indexing pipeline orchestrator."""

from pathlib import Path
from types import SimpleNamespace

from graphrag.chunking import chunk_corpus, ingest_corpus
from graphrag.communities import cluster_run
from graphrag.extract import run_extraction
from graphrag.graph import build_graph
from graphrag.llm import CachedLLM
from graphrag.reports import generate_reports


def run_index(
    input_path: Path,
    run_dir: Path,
    llm: CachedLLM,
    cfg: SimpleNamespace,
    limit_extract: int | None = None,
) -> dict:
    ingest_corpus(input_path, run_dir)
    chunk_corpus(run_dir, size=cfg.chunking.size, overlap=cfg.chunking.overlap)
    ex_stats = run_extraction(run_dir, llm, cfg, limit=limit_extract)
    _, g_stats = build_graph(run_dir, llm, cfg)
    _, c_counts = cluster_run(run_dir, cfg)
    _, r_stats = generate_reports(run_dir, llm, cfg)
    return {
        "extract": ex_stats,
        "graph": g_stats,
        "communities": c_counts,
        "reports": r_stats,
    }
