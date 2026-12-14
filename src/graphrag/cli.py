"""CLI entry point for graphrag."""

import json
import re
from pathlib import Path

import pandas as pd
import typer

from graphrag.chunking import chunk_corpus, ingest_corpus
from graphrag.communities import cluster_run
from graphrag.config import load_config
from graphrag.eval.judge import compute_audit_agreement
from graphrag.eval.questions import generate_questions
from graphrag.eval.runner import run_evaluation
from graphrag.extract import run_extraction
from graphrag.graph import build_graph
from graphrag.index import run_index
from graphrag.llm import CachedLLM
from graphrag.query.global_search import global_search
from graphrag.query.text_summ import text_summ_search
from graphrag.query.vector_rag import embed_chunks, vector_search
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
def embed(run: Path, config: Path | None = None) -> None:
    cfg = load_config(config)
    index, _ = embed_chunks(run, cfg)
    typer.echo(f"Embedded {index.ntotal} chunks (dim={index.d}) -> {run / 'chunks.faiss'}")


@app.command()
def query(
    run: Path,
    question: str,
    mode: str = "global",
    level: int | None = None,
    config: Path | None = None,
    fmt: str = "multiple paragraphs",
) -> None:
    cfg, llm = _llm(run, config)
    if mode == "global":
        reports = pd.read_parquet(run / "community_reports.parquet")
        res = global_search(question, reports, llm, cfg, level=level, fmt=fmt)
        meta = (
            f"level=C{res['level']}, reports={res['n_reports']}, "
            f"map_calls={res['n_map_calls']}, kept={res['n_kept']}"
        )
    elif mode == "ss":
        res = vector_search(question, run, llm, cfg, fmt=fmt)
        meta = f"mode=ss, chunks={res['n_chunks']}, ctx_tokens={res['ctx_tokens']}"
    elif mode == "ts":
        units = pd.read_parquet(run / "text_units.parquet")
        res = text_summ_search(question, units, llm, cfg, fmt=fmt)
        meta = f"mode=ts, chunks={res['n_chunks']}, map_calls={res['n_map_calls']}, kept={res['n_kept']}"
    else:
        raise typer.BadParameter(f"Unsupported mode: {mode} (use 'global', 'ss', or 'ts').")

    typer.echo(res["answer"])
    s = res["llm"]
    typer.echo(f"\n[{meta}, calls={s['calls']}, tok_in={s['tok_in']}, tok_out={s['tok_out']}]")


def _read_desc(desc_or_path: str) -> str:
    p = Path(desc_or_path)
    return p.read_text(encoding="utf-8").strip() if p.is_file() else desc_or_path


@app.command()
def evalgen(
    corpus_desc: str,
    out: Path | None = None,
    corpus_name: str = "corpus",
    config: Path | None = None,
    k: int | None = None,
    n: int | None = None,
    m: int | None = None,
    dev_size: int | None = None,
) -> None:
    cfg = load_config(config)
    target = out or Path(f"data/questions/{corpus_name}_v1.json")
    llm = CachedLLM.from_config(cfg, log_path=target.parent / "evalgen_calls.jsonl")
    payload = generate_questions(
        _read_desc(corpus_desc),
        llm,
        cfg,
        out_path=target,
        corpus_name=corpus_name,
        k=k,
        n=n,
        m=m,
        dev_size=dev_size,
    )
    typer.echo(
        f"Generated {payload['n_total']} questions "
        f"(dev={payload['n_dev']}, test={payload['n_test']}) -> {target}"
    )


@app.command()
def evaluate(
    run: Path,
    questions: Path | None = None,
    out: Path | None = None,
    desc: str | None = None,
    split: str = "dev",
    limit: int | None = None,
    conditions: str | None = None,
    all_pairs: bool = False,
    skip_claims: bool = False,
    config: Path | None = None,
    judge_config: Path | None = None,
) -> None:
    cfg, llm = _llm(run, config)
    q_path = questions or Path(f"data/questions/{run.name}_v1.json")
    out_path = out or Path(f"results/{run.name}_{split}.json")
    if not q_path.exists():
        if not desc:
            raise typer.BadParameter(f"Missing {q_path}; pass --desc to generate questions.")
        generate_questions(_read_desc(desc), llm, cfg, out_path=q_path, corpus_name=run.name)
    judge_llm = (
        CachedLLM.from_config(load_config(judge_config), log_path=run / "judge_calls.jsonl")
        if judge_config
        else None
    )
    conds = [c.strip() for c in conditions.split(",") if c.strip()] if conditions else None
    res = run_evaluation(
        run,
        q_path,
        out_path,
        cfg,
        llm,
        judge_llm=judge_llm,
        conditions=conds,
        split=split,
        limit=limit,
        all_pairs=all_pairs,
        skip_claims=skip_claims,
    )
    typer.echo(
        f"Evaluated {res['n_questions']} {res['split']} questions across {len(res['pairs'])} pairs "
        f"(order_a_first={res['order_a_first_rate']:.2%}, parse_fail={res['n_parse_failed']}) "
        f"-> {out_path}"
    )


@app.command()
def audit(audit_file: Path) -> None:
    items = json.loads(audit_file.read_text(encoding="utf-8"))
    labeled = [x for x in items if x.get("human_winner") is not None]
    if not labeled:
        raise typer.BadParameter(f"No labeled items found in {audit_file} (set human_winner).")
    res = compute_audit_agreement(
        [int(x["human_winner"]) for x in labeled],
        [int(x["_judge_raw_winner"]) for x in labeled],
    )
    status = "PASS (>=60%)" if res["agreement"] >= 0.6 else "FAIL (<60%)"
    typer.echo(
        f"Audit n={res['n']}/{len(items)}: agreement={res['agreement']:.1%}, "
        f"kappa={res['kappa']:.3f} [{status}]"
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
