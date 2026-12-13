"""Knowledge graph aggregation and description summarization."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd

from graphrag.config import load_prompt, write_done
from graphrag.llm import CachedLLM


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(s for x in items if x and (s := x.strip())))


def _summarize(
    jobs: list[tuple[str, list[str]]], llm: CachedLLM | None, cfg: SimpleNamespace
) -> dict[str, str]:
    cap = cfg.graph.max_descriptions_per_node
    single = {k: v[0] if v else "" for k, v in jobs if len(v) <= 1 or llm is None}
    multi = [(k, v[:cap]) for k, v in jobs if len(v) > 1 and llm is not None]
    if not multi or llm is None:
        return {**single, **{k: " ".join(v) for k, v in multi}}

    tmpl = load_prompt(f"summarize_desc_{cfg.extraction.prompt_version}.txt")
    prompts = [
        (
            [{"role": "user", "content": tmpl.format(name=k, descriptions="\n- ".join([""] + v))}],
            False,
        )
        for k, v in multi
    ]
    outs = llm.map(prompts, workers=cfg.llm.concurrency)
    return {**single, **{k: out.strip() for (k, _), out in zip(multi, outs)}}


def build_graph(
    run_dir: Path, llm: CachedLLM | None, cfg: SimpleNamespace
) -> tuple[nx.Graph, dict]:
    raw_e = pd.read_parquet(run_dir / "raw_entities.parquet")
    raw_r = pd.read_parquet(run_dir / "raw_relationships.parquet")

    e_desc, e_type, e_chunks = defaultdict(list), defaultdict(Counter), defaultdict(set)
    for r in raw_e.itertuples(index=False):
        e_desc[r.name].append(r.description)
        e_type[r.name][r.type] += 1
        e_chunks[r.name].add(r.chunk_id)

    edge_desc, edge_str, edge_chunks = defaultdict(list), defaultdict(list), defaultdict(set)
    for r in raw_r.itertuples(index=False):
        a, b = sorted((r.source, r.target))
        if a == b or a not in e_desc or b not in e_desc:
            continue
        edge_desc[(a, b)].append(r.description)
        edge_str[(a, b)].append(int(r.strength))
        edge_chunks[(a, b)].add(r.chunk_id)

    node_text = _summarize([(n, _unique(ds)) for n, ds in sorted(e_desc.items())], llm, cfg)
    edge_text = _summarize(
        [(f"{u} -- {v}", _unique(ds)) for (u, v), ds in sorted(edge_desc.items())], llm, cfg
    )

    G = nx.Graph()
    for n in sorted(e_desc):
        G.add_node(
            n,
            type=e_type[n].most_common(1)[0][0],
            description=node_text[n],
            chunks=sorted(e_chunks[n]),
        )
    for u, v in sorted(edge_desc):
        s = edge_str[(u, v)]
        w = len(s) if cfg.graph.edge_weight == "count" else sum(s)
        G.add_edge(
            u,
            v,
            weight=float(w),
            description=edge_text[f"{u} -- {v}"],
            mean_strength=sum(s) / len(s),
            chunks=sorted(edge_chunks[(u, v)]),
        )

    ent_rows = [
        {
            "entity_id": i,
            "name": n,
            "type": d["type"],
            "description": d["description"],
            "degree": G.degree(n),
            "chunk_ids": d["chunks"],
        }
        for i, (n, d) in enumerate(G.nodes(data=True))
    ]
    rel_rows = [
        {
            "rel_id": i,
            "source": u,
            "target": v,
            "description": d["description"],
            "weight": d["weight"],
            "mean_strength": d["mean_strength"],
            "chunk_ids": d["chunks"],
        }
        for i, (u, v, d) in enumerate(G.edges(data=True))
    ]
    pd.DataFrame(
        ent_rows, columns=["entity_id", "name", "type", "description", "degree", "chunk_ids"]
    ).to_parquet(run_dir / "entities.parquet", index=False)
    pd.DataFrame(
        rel_rows,
        columns=[
            "rel_id",
            "source",
            "target",
            "description",
            "weight",
            "mean_strength",
            "chunk_ids",
        ],
    ).to_parquet(run_dir / "relationships.parquet", index=False)

    G_xml = G.copy()
    for _, attr in G_xml.nodes(data=True):
        attr["chunks"] = json.dumps(attr["chunks"])
    for _, _, attr in G_xml.edges(data=True):
        attr["chunks"] = json.dumps(attr["chunks"])
    nx.write_graphml(G_xml, run_dir / "graph.graphml")

    degrees = [d for _, d in G.degree()] or [0]
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    top_hubs = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:20]
    stats = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": round(nx.density(G), 6) if G.number_of_nodes() > 1 else 0.0,
        "n_components": len(comps),
        "lcc_size": comps[0] if comps else 0,
        "degree_p50": float(np.percentile(degrees, 50)),
        "degree_p90": float(np.percentile(degrees, 90)),
        "top_hubs": [{"name": n, "degree": d} for n, d in top_hubs],
    }
    write_done(run_dir, "graph", **stats)
    return G, stats
