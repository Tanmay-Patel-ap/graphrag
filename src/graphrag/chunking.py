"""Document ingestion and overlapping token-window chunking."""

import json
import unicodedata
from pathlib import Path

import pandas as pd

from graphrag.config import write_done
from graphrag.tokens import decode, encode


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").strip()


def chunk_text(text: str, size: int = 600, overlap: int = 100) -> list[dict]:
    if not 0 <= overlap < size:
        raise ValueError(f"Invalid chunking window: size={size}, overlap={overlap}")
    clean = normalize_text(text)
    if not clean:
        return []

    toks = encode(clean)
    step = size - overlap
    out, i = [], 0
    while i < len(toks):
        win = toks[i : i + size]
        out.append({"start_token": i, "text": decode(win), "n_tokens": len(win)})
        if i + size >= len(toks):
            break
        i += step
    return out


def _read_records(path: Path) -> list[dict[str, str]]:
    if path.suffix not in {".txt", ".md", ".json", ".jsonl"}:
        return []
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".txt", ".md"}:
        items = [{"doc_id": path.stem, "text": text}]
    elif path.suffix == ".json":
        raw = json.loads(text)
        items = raw if isinstance(raw, list) else [raw]
    else:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]

    return [
        {
            "doc_id": str(it.get("doc_id") or f"{path.stem}_{i}"),
            "title": str(it.get("title") or path.stem),
            "text": str(it.get("text") or it.get("body") or ""),
            "source": str(it.get("source") or path),
        }
        for i, it in enumerate(items)
    ]


def ingest_corpus(input_path: Path, out_dir: Path) -> pd.DataFrame:
    files = (
        [input_path]
        if input_path.is_file()
        else sorted(p for p in input_path.rglob("*") if p.is_file())
    )
    rows = []
    for fp in files:
        for rec in _read_records(fp):
            if body := normalize_text(rec["text"]):
                rows.append({**rec, "text": body})
    if not rows:
        raise ValueError(f"No readable non-empty documents found at {input_path}")

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "documents.parquet", index=False)
    write_done(out_dir, "ingest", n_documents=len(df))
    return df


def chunk_corpus(run_dir: Path, size: int = 600, overlap: int = 100) -> pd.DataFrame:
    docs = pd.read_parquet(run_dir / "documents.parquet")
    rows = [
        {"chunk_id": f"{doc.doc_id}__c{i:04d}", "doc_id": doc.doc_id, **c}
        for doc in docs.itertuples(index=False)
        for i, c in enumerate(chunk_text(doc.text, size=size, overlap=overlap))
    ]
    df = pd.DataFrame(rows)
    df.to_parquet(run_dir / "text_units.parquet", index=False)
    total = int(df["n_tokens"].sum()) if len(df) else 0
    write_done(run_dir, "chunk", n_chunks=len(df), total_tokens=total)
    return df
