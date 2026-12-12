"""CLI entry point for graphrag."""

from pathlib import Path

import typer

from graphrag.chunking import chunk_corpus, ingest_corpus
from graphrag.config import load_config
from graphrag.extract import run_extraction
from graphrag.llm import CachedLLM

app = typer.Typer(no_args_is_help=True)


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
    cfg = load_config(config)
    llm = CachedLLM.from_config(cfg, log_path=run / "llm_calls.jsonl")
    stats = run_extraction(run, llm, cfg, limit=limit)
    typer.echo(
        f"Extracted {stats['n_ok']}/{stats['n_chunks']} chunks "
        f"(fail={stats['fail_rate']:.1%}, ents={stats['n_entities']}, "
        f"rels={stats['n_relationships']}, dropped={stats['n_dangling']})"
    )
    if stats["n_chunks"] >= 20 and stats["fail_rate"] > 0.05:
        typer.echo("WARNING: parse failure rate exceeds 5%; inspect errors.jsonl.", err=True)


if __name__ == "__main__":
    app()
