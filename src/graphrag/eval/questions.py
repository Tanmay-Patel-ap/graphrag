"""Algorithm 1 global question generation, cosine deduplication, and dev/test splitting."""

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from graphrag.config import load_prompt
from graphrag.llm import CachedLLM, strip_fences
from graphrag.query.vector_rag import encode_texts, load_embedder


def _parse_items(raw: str) -> list[str]:
    try:
        obj = json.loads(strip_fences(raw))
    except json.JSONDecodeError:
        return []
    if isinstance(obj, dict):
        for key in ("items", "personas", "tasks", "questions"):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            obj = next((v for v in obj.values() if isinstance(v, list)), [])
    if not isinstance(obj, list):
        return []
    return [s for x in obj if (s := str(x).strip())]


def dedup_by_embedding(
    texts: list[str],
    threshold: float = 0.9,
    embedder: Any = None,
    cfg: SimpleNamespace | None = None,
) -> list[str]:
    seen_norm: set[str] = set()
    unique = []
    for t in texts:
        norm = " ".join(t.lower().split())
        if norm and norm not in seen_norm:
            seen_norm.add(norm)
            unique.append(t.strip())
    if len(unique) <= 1 or (embedder is None and cfg is None):
        return unique

    model = embedder or load_embedder(cfg)
    vecs = encode_texts(model, unique, batch_size=cfg.embedding.batch_size if cfg else 64)
    kept_idx: list[int] = []
    for i in range(len(unique)):
        if not kept_idx or float((vecs[kept_idx] @ vecs[i]).max()) <= threshold:
            kept_idx.append(i)
    return [unique[i] for i in kept_idx]


def generate_questions(
    corpus_desc: str,
    llm: CachedLLM,
    cfg: SimpleNamespace,
    out_path: Path | None = None,
    corpus_name: str = "corpus",
    embedder: Any = None,
    k: int | None = None,
    n: int | None = None,
    m: int | None = None,
    dev_size: int | None = None,
) -> dict:
    ver = cfg.extraction.prompt_version
    k = cfg.eval.personas if k is None else k
    n = cfg.eval.tasks if n is None else n
    m = cfg.eval.questions_per_task if m is None else m
    dev_n = cfg.eval.dev_size if dev_size is None else dev_size
    target = k * n * m

    p_tmpl = load_prompt(f"eval_persona_{ver}.txt")
    t_tmpl = load_prompt(f"eval_task_{ver}.txt")
    q_tmpl = load_prompt(f"eval_question_{ver}.txt")

    def _ask_list(tmpl: str, extra: dict | None = None, **fmt: Any) -> list[str]:
        return _parse_items(
            llm.chat(
                [{"role": "user", "content": tmpl.format(desc=corpus_desc, **fmt)}],
                json_mode=True,
                prompt_version=ver,
                **(extra or {}),
            )
        )

    personas = _ask_list(p_tmpl, k=k)[:k]
    pairs: list[tuple[str, str]] = []
    raw_items: list[dict[str, str]] = []
    for persona in personas:
        for task in _ask_list(t_tmpl, persona=persona, n=n)[:n]:
            pairs.append((persona, task))
            qs = _ask_list(q_tmpl, persona=persona, task=task, m=m)[:m]
            raw_items.extend({"persona": persona, "task": task, "question": q} for q in qs)

    model = embedder or load_embedder(cfg)

    def _dedup_records(items: list[dict[str, str]]) -> list[dict[str, str]]:
        kept_texts = set(
            dedup_by_embedding(
                [x["question"] for x in items],
                threshold=cfg.eval.dedup_threshold,
                embedder=model,
                cfg=cfg,
            )
        )
        out, added = [], set()
        for it in items:
            if it["question"] in kept_texts and it["question"] not in added:
                added.add(it["question"])
                out.append(it)
        return out

    deduped = _dedup_records(raw_items)
    for round_idx in range(1, 3):
        if len(deduped) >= target or not pairs:
            break
        for persona, task in pairs:
            if len(deduped) >= target:
                break
            qs = _ask_list(q_tmpl, extra={"topup": round_idx}, persona=persona, task=task, m=m)
            raw_items.extend({"persona": persona, "task": task, "question": q} for q in qs)
            deduped = _dedup_records(raw_items)

    deduped = deduped[:target]
    indices = list(range(len(deduped)))
    random.Random(cfg.run.seed).shuffle(indices)
    dev_idx = set(indices[: min(dev_n, len(deduped))])

    questions = [
        {
            "id": f"q{i:03d}",
            "question": item["question"],
            "persona": item["persona"],
            "task": item["task"],
            "split": "dev" if i in dev_idx else "test",
        }
        for i, item in enumerate(deduped)
    ]
    payload = {
        "corpus": corpus_name,
        "corpus_desc": corpus_desc,
        "desc_sha256": hashlib.sha256(corpus_desc.encode("utf-8")).hexdigest(),
        "seed": cfg.run.seed,
        "model": llm.model,
        "n_total": len(questions),
        "n_dev": sum(1 for q in questions if q["split"] == "dev"),
        "n_test": sum(1 for q in questions if q["split"] == "test"),
        "questions": questions,
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_questions(path: Path, split: str | None = None, limit: int | None = None) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    qs = data["questions"] if isinstance(data, dict) else data
    if split:
        qs = [q for q in qs if q.get("split") == split]
    return qs[:limit] if limit else qs
