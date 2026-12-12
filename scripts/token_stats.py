"""Print document and token statistics for a raw corpus folder or documents.parquet."""

import sys
from pathlib import Path

import pandas as pd

from graphrag.chunking import _read_records
from graphrag.tokens import n_tokens


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    if target.suffix == ".parquet":
        texts = pd.read_parquet(target)["text"].tolist()
    else:
        files = (
            [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        )
        texts = [r["text"] for fp in files for r in _read_records(fp) if r["text"].strip()]
    counts = [n_tokens(t) for t in texts]
    total = sum(counts)
    mean = total / len(counts) if counts else 0
    print(f"docs={len(counts)} total_tokens={total:,} mean_tokens={mean:.1f}")


if __name__ == "__main__":
    main()
