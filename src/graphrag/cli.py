"""CLI entry point for graphrag."""

from pathlib import Path

import typer

from graphrag.chunking import chunk_corpus, ingest_corpus
from graphrag.config import load_config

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


if __name__ == "__main__":
    app()
