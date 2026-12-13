"""CLI entry point for graphrag."""

import re
from pathlib import Path

import pandas as pd
import typer

from graphrag.chunking import chunk_corpus, ingest_corpus
from graphrag.communities import cluster_run
from graphrag.config import load_config
from graphrag.extract import run_extraction
from graphrag.graph import build_graph
from graphrag.index import run_index
from graphrag.llm import CachedLLM
from graphrag.query.global_search import global_search
from graphrag.reports import generate_reports, inspect_reports

app = typer.Typer(no_args_is_help=True)


def _llm(run: Path, config: Path | None) -> tuple:
    cfg = load_config(config)
    return cfg, CachedLLM.from_config(cfg, log_path=run / "llm_calls.jsonl")


@app.command()
def ingest(input_path: Path, out: Path) -> None:
    df = ingest_corpus(input_path, out)
    typer.echo(f"Ingested {len(df)} documents -> {out / 'documents.parquet'}")


@app.command()
def chunk(
    run: Path,
    config: Path | None = None,
    size: int | None = None,
    overlap: int | None = None,
) -> None:
    cfg = load_config(config)
    df = chunk_corpus(
        run,
        size=size if size is not None else cfg.chunking.size,
        overlap=overlap if overlap is not None else cfg.chunking.overlap,
    )
    typer.echo(f"Created {len(df)} chunks -> {run / 'text_units.parquet'}")


@app.command()
def extract(run: Path, config: Path | None = None, limit: int | None = None) -> None:
    cfg, llm = _llm(run, config)
    stats = run_extraction(run, llm, cfg, limit=limit)
    typer.echo(
        f"Extracted {stats['n_ok']}/{stats['n_chunks']} chunks "
        f"(fail={stats['fail_rate']:.1%}, ents={stats['n_entities']}, "
        f"rels={stats['n_relationships']}, dropped={stats['n_dangling']})"
    )
    if stats["n_chunks"] >= 20 and stats["fail_rate"] > 0.05:
        typer.echo("WARNING: parse failure rate exceeds 5%; inspect errors.jsonl.", err=True)


@app.command()
def graph(run: Path, config: Path | None = None) -> None:
    cfg, llm = _llm(run, config)
    _, s = build_graph(run, llm, cfg)
    typer.echo(f"Graph: {s['n_nodes']} nodes, {s['n_edges']} edges, lcc={s['lcc_size']}")


@app.command()
def cluster(run: Path, config: Path | None = None) -> None:
    cfg = load_config(config)
    df, counts = cluster_run(run, cfg)
    typer.echo(f"Clustered {len(df)} communities: {counts}")


@app.command()
def report(run: Path, config: Path | None = None) -> None:
    cfg, llm = _llm(run, config)
    _, s = generate_reports(run, llm, cfg)
    typer.echo(
        f"Generated {s['n_reports']} reports (fallbacks={s['n_fallbacks']}, levels={s['levels']})"
    )


@app.command()
def index(
    input_path: Path,
    run: Path,
    config: Path | None = None,
    limit: int | None = None,
) -> None:
    cfg, llm = _llm(run, config)
    s = run_index(input_path, run, llm, cfg, limit_extract=limit)
    typer.echo(
        f"Indexed {s['graph']['n_nodes']} nodes, {s['graph']['n_edges']} edges, "
        f"{s['reports']['n_reports']} reports -> {run}"
    )


@app.command()
def query(
    run: Path,
    question: str,
    mode: str = "global",
    level: int | None = None,
    config: Path | None = None,
    fmt: str = "multiple paragraphs",
) -> None:
    if mode != "global":
        raise typer.BadParameter(f"Unsupported mode: {mode} (use 'global').")
    cfg, llm = _llm(run, config)
    reports = pd.read_parquet(run / "community_reports.parquet")
    res = global_search(question, reports, llm, cfg, level=level, fmt=fmt)
    typer.echo(res["answer"])
    typer.echo(
        f"\n[level=C{res['level']}, reports={res['n_reports']}, "
        f"map_calls={res['n_map_calls']}, kept={res['n_kept']}, "
        f"calls={res['llm']['calls']}, tok_in={res['llm']['tok_in']}, tok_out={res['llm']['tok_out']}]"
    )


@app.command()
def inspect(run: Path, ref: str) -> None:
    ids = [int(x) for x in re.findall(r"\d+", ref)]
    items = inspect_reports(run, ids)
    if not items:
        typer.echo(f"No reports matched: {ref}")
        return
    for item in items:
        typer.echo(
            f"=== Report {item['community_id']} (C{item['level']}, rating={item['rating']}) ==="
        )
        typer.echo(item["text"])
        ents = ", ".join(f"{e['name']} ({e['type']})" for e in item["entities"])
        typer.echo(f"\nEntities: {ents}")
        for ch in item["chunks"]:
            preview = ch["text"].replace("\n", " ")[:180]
            typer.echo(f"- [{ch['chunk_id']}] {preview}...")
        typer.echo("")


if __name__ == "__main__":
    app()
