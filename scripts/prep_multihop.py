"""Download and optionally subset the MultiHop-RAG corpus from Hugging Face."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from graphrag.tokens import n_tokens

CORPUS_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/multihop.jsonl"))
    ap.add_argument("--limit", type=int, default=None, help="Optional deterministic subset size")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = urllib.request.urlopen(CORPUS_URL, timeout=60).read()
    digest = hashlib.sha256(raw).hexdigest()
    items = json.loads(raw.decode("utf-8"))

    seen, docs = set(), []
    for i, it in enumerate(items):
        body = (it.get("body") or it.get("text") or "").strip()
        if not body or body in seen:
            continue
        seen.add(body)
        docs.append(
            {
                "doc_id": f"mh_{i:04d}",
                "title": (it.get("title") or "").strip(),
                "text": body,
                "source": it.get("url") or CORPUS_URL,
            }
        )

    if args.limit and args.limit < len(docs):
        docs = random.Random(args.seed).sample(docs, args.limit)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
    toks = sum(n_tokens(d["text"]) for d in docs)
    print(f"Saved {len(docs)} docs ({toks:,} tokens) -> {args.out} (sha256={digest[:12]}...)")


if __name__ == "__main__":
    main()
