"""Hierarchical Leiden community detection (Paper §3.1.4)."""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import igraph as ig
import leidenalg
import networkx as nx
import pandas as pd

from graphrag.config import write_done


def _leiden_split(G: nx.Graph, nodes: set[str], level: int, seed: int) -> list[set[str]]:
    sub = G.subgraph(nodes)
    if sub.number_of_edges() == 0:
        return [set(nodes)]
    order = sorted(sub.nodes())
    idx = {n: i for i, n in enumerate(order)}
    edges = [(idx[u], idx[v]) for u, v in sub.edges()]
    ig_g = ig.Graph(n=len(order), edges=edges, directed=False)
    ig_g.es["weight"] = [float(sub[u][v].get("weight", 1.0)) for u, v in sub.edges()]
    part = leidenalg.find_partition(
        ig_g, leidenalg.ModularityVertexPartition, weights="weight", seed=seed + level
    )
    return [{order[i] for i in group} for group in part]


def _recurse_igraph(
    G: nx.Graph,
    nodes: set[str],
    level: int,
    parent_id: int | None,
    max_size: int,
    seed: int,
    cid_gen: count,
    rows: list[dict],
) -> None:
    if len(nodes) <= max_size or G.subgraph(nodes).number_of_edges() == 0:
        if parent_id is None:
            rows.append(
                {
                    "community_id": next(cid_gen),
                    "level": level,
                    "parent_id": None,
                    "entity_ids": sorted(nodes),
                }
            )
        return

    groups = _leiden_split(G, nodes, level, seed)
    if len(groups) <= 1:
        if parent_id is None:
            rows.append(
                {
                    "community_id": next(cid_gen),
                    "level": level,
                    "parent_id": None,
                    "entity_ids": sorted(nodes),
                }
            )
        return

    for grp in sorted(groups, key=lambda s: (-len(s), min(s))):
        cid = next(cid_gen)
        rows.append(
            {"community_id": cid, "level": level, "parent_id": parent_id, "entity_ids": sorted(grp)}
        )
        if len(grp) > max_size:
            _recurse_igraph(G, grp, level + 1, cid, max_size, seed, cid_gen, rows)


def _detect_graspologic(G: nx.Graph, max_size: int, seed: int) -> list[dict]:
    from graspologic.partition import hierarchical_leiden

    parts = hierarchical_leiden(G, max_cluster_size=max_size, random_seed=seed)
    grouped: dict[tuple[int, int], dict] = {}
    for p in parts:
        c = grouped.setdefault(
            (p.level, p.cluster),
            {"level": p.level, "raw_id": p.cluster, "raw_parent": p.parent_cluster, "nodes": []},
        )
        c["nodes"].append(p.node)

    id_map = {(k[0], k[1]): i for i, k in enumerate(sorted(grouped))}
    rows = []
    for (lvl, raw_id), c in sorted(grouped.items()):
        pid = id_map.get((lvl - 1, c["raw_parent"])) if c["raw_parent"] is not None else None
        rows.append(
            {
                "community_id": id_map[(lvl, raw_id)],
                "level": lvl,
                "parent_id": pid,
                "entity_ids": sorted(c["nodes"]),
            }
        )
    return rows


def detect_communities(G: nx.Graph, cfg: SimpleNamespace) -> pd.DataFrame:
    cols = ["community_id", "level", "parent_id", "entity_ids", "size"]
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=cols)

    max_size = cfg.leiden.max_cluster_size
    seed = cfg.run.seed
    comps = sorted((set(c) for c in nx.connected_components(G)), key=len, reverse=True)

    if cfg.leiden.backend == "graspologic":
        target = G.subgraph(comps[0]).copy() if cfg.leiden.use_lcc else G
        rows = _detect_graspologic(target, max_size, seed)
        cid_gen = count(max((r["community_id"] for r in rows), default=-1) + 1)
        if cfg.leiden.use_lcc:
            for comp in comps[1:]:
                rows.append(
                    {
                        "community_id": next(cid_gen),
                        "level": 0,
                        "parent_id": None,
                        "entity_ids": sorted(comp),
                    }
                )
    else:
        rows, cid_gen = [], count(0)
        if cfg.leiden.use_lcc:
            _recurse_igraph(G, comps[0], 0, None, max_size, seed, cid_gen, rows)
            for comp in comps[1:]:
                rows.append(
                    {
                        "community_id": next(cid_gen),
                        "level": 0,
                        "parent_id": None,
                        "entity_ids": sorted(comp),
                    }
                )
        else:
            for comp in comps:
                _recurse_igraph(G, comp, 0, None, max_size, seed, cid_gen, rows)

    # Project leaf communities downward so every level partitions all nodes.
    max_level = max(r["level"] for r in rows)
    for lvl in range(max_level):
        parents_with_children = {r["parent_id"] for r in rows if r["level"] == lvl + 1}
        for r in [
            x for x in rows if x["level"] == lvl and x["community_id"] not in parents_with_children
        ]:
            rows.append(
                {
                    "community_id": next(cid_gen),
                    "level": lvl + 1,
                    "parent_id": r["community_id"],
                    "entity_ids": list(r["entity_ids"]),
                }
            )

    for r in rows:
        r["size"] = len(r["entity_ids"])

    df = (
        pd.DataFrame(rows, columns=cols)
        .sort_values(["level", "community_id"])
        .reset_index(drop=True)
    )
    expected = set(G.nodes())
    for lvl, grp in df.groupby("level"):
        seen = [n for ids in grp["entity_ids"] for n in ids]
        if len(seen) != len(expected) or set(seen) != expected:
            raise AssertionError(f"Level {lvl} is not a disjoint full partition of graph nodes")
    return df


def cluster_run(run_dir: Path, cfg: SimpleNamespace) -> tuple[pd.DataFrame, dict]:
    ents = pd.read_parquet(run_dir / "entities.parquet")
    rels = pd.read_parquet(run_dir / "relationships.parquet")
    G = nx.Graph()
    for e in ents.itertuples(index=False):
        G.add_node(e.name, type=e.type, description=e.description)
    for r in rels.itertuples(index=False):
        G.add_edge(r.source, r.target, weight=float(r.weight), description=r.description)

    df = detect_communities(G, cfg)
    df.to_parquet(run_dir / "communities.parquet", index=False)
    counts = {
        f"C{int(lvl)}": int(cnt) for lvl, cnt in df["level"].value_counts().sort_index().items()
    }
    write_done(run_dir, "cluster", n_communities=len(df), levels=counts)
    return df, counts
