import json
from types import SimpleNamespace

import networkx as nx
import pandas as pd

from graphrag.communities import cluster_run, detect_communities
from graphrag.config import load_config
from graphrag.graph import build_graph
from graphrag.index import run_index
from graphrag.llm import CachedLLM
from graphrag.reports import generate_reports


class MockClient:
    def __init__(self, fn):
        self.calls = 0
        self.fn = fn
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        text = self.fn(kwargs["messages"], self.calls)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=20),
        )


def _valid_report(title="Community Report"):
    return json.dumps(
        {
            "title": title,
            "summary": "Summary of entities.",
            "rating": 7.5,
            "rating_explanation": "Central cluster.",
            "findings": [{"summary": "Key link", "explanation": "Grounded [Data: Entities (0)]"}],
        }
    )


def test_build_graph_aggregates_and_summarizes(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame(
        [
            {"chunk_id": "c0", "name": "ALICE", "type": "PERSON", "description": "Researcher."},
            {"chunk_id": "c1", "name": "ALICE", "type": "PERSON", "description": "Works at Lab."},
            {
                "chunk_id": "c1",
                "name": "ALICE",
                "type": "ORGANIZATION",
                "description": "Works at Lab.",
            },
            {"chunk_id": "c0", "name": "BOB", "type": "PERSON", "description": "Engineer."},
        ]
    ).to_parquet(run_dir / "raw_entities.parquet", index=False)
    pd.DataFrame(
        [
            {
                "chunk_id": "c0",
                "source": "ALICE",
                "target": "BOB",
                "description": "Met.",
                "strength": 6,
            },
            {
                "chunk_id": "c1",
                "source": "BOB",
                "target": "ALICE",
                "description": "Collaborate.",
                "strength": 8,
            },
            {
                "chunk_id": "c1",
                "source": "ALICE",
                "target": "ALICE",
                "description": "Self",
                "strength": 10,
            },
        ]
    ).to_parquet(run_dir / "raw_relationships.parquet", index=False)

    client = MockClient(lambda _m, _c: "Combined summary.")
    llm = CachedLLM("http://fake/v1", "none", "mock", tmp_path / "cache", client=client)
    cfg = load_config()
    G, stats = build_graph(run_dir, llm, cfg)

    assert stats["n_nodes"] == 2 and stats["n_edges"] == 1
    assert G.nodes["ALICE"]["type"] == "PERSON"
    assert G.nodes["ALICE"]["description"] == "Combined summary."
    assert G["ALICE"]["BOB"]["weight"] == 2.0
    assert G["ALICE"]["BOB"]["mean_strength"] == 7.0
    assert (run_dir / "graph.graphml").exists()
    assert (run_dir / "entities.parquet").exists()
    assert (run_dir / "relationships.parquet").exists()


def test_detect_communities_partition_invariants():
    # Two dense cliques bridged by one edge + one disconnected 2-node component.
    G = nx.Graph()
    for grp in ([f"A{i}" for i in range(6)], [f"B{i}" for i in range(6)]):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                G.add_edge(grp[i], grp[j], weight=3.0)
    G.add_edge("A0", "B0", weight=0.5)
    G.add_edge("X0", "X1", weight=1.0)

    cfg = load_config()
    cfg.leiden.max_cluster_size = 4
    df = detect_communities(G, cfg)

    assert len(df) > 0
    all_nodes = set(G.nodes())
    for _, grp in df.groupby("level"):
        flat = [n for ids in grp["entity_ids"] for n in ids]
        assert len(flat) == len(all_nodes)
        assert set(flat) == all_nodes


def test_generate_reports_bottom_up_and_fallback(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame(
        [
            {"chunk_id": "c0", "name": f"N{i}", "type": "PERSON", "description": f"Desc {i} " * 25}
            for i in range(8)
        ]
    ).to_parquet(run_dir / "raw_entities.parquet", index=False)
    rels = [
        {"chunk_id": "c0", "source": "N0", "target": "N1", "description": "R01", "strength": 8},
        {"chunk_id": "c0", "source": "N1", "target": "N2", "description": "R12", "strength": 8},
        {"chunk_id": "c0", "source": "N2", "target": "N3", "description": "R23", "strength": 8},
        {"chunk_id": "c0", "source": "N0", "target": "N3", "description": "R03", "strength": 8},
        {"chunk_id": "c0", "source": "N4", "target": "N5", "description": "R45", "strength": 8},
        {"chunk_id": "c0", "source": "N5", "target": "N6", "description": "R56", "strength": 8},
        {"chunk_id": "c0", "source": "N6", "target": "N7", "description": "R67", "strength": 8},
        {"chunk_id": "c0", "source": "N4", "target": "N7", "description": "R47", "strength": 8},
        {"chunk_id": "c0", "source": "N0", "target": "N4", "description": "Bridge", "strength": 2},
    ]
    pd.DataFrame(rels).to_parquet(run_dir / "raw_relationships.parquet", index=False)

    cfg = load_config()
    cfg.leiden.max_cluster_size = 4
    cfg.reports.context_tokens = 250
    build_graph(run_dir, None, cfg)
    cluster_run(run_dir, cfg)

    # First community fails twice -> triggers fallback; all others succeed.
    def handler(_m, call_idx):
        return "bad json" if call_idx <= 2 else _valid_report(f"Report {call_idx}")

    llm = CachedLLM(
        "http://fake/v1", "none", "mock", tmp_path / "cache", client=MockClient(handler)
    )
    df, stats = generate_reports(run_dir, llm, cfg)

    assert len(df) > 0
    assert stats["n_fallbacks"] == 1
    assert (run_dir / "community_reports.parquet").exists()
    assert (run_dir / "report.done").exists()


def test_full_index_pipeline_mock_llm(tmp_path):
    corpus = tmp_path / "doc.txt"
    corpus.write_text(
        "Alice leads LabX in London. Bob collaborates with Alice at LabX. "
        "LabX develops GraphRAG systems with Carol in Berlin.",
        encoding="utf-8",
    )

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "Return ONLY valid JSON:" in txt and '"findings"' in txt:
            return _valid_report("LabX Community")
        if "missed" in txt:
            return '{"missed": false}'
        if "Combine these descriptions" in txt:
            return "Merged description."
        return json.dumps(
            {
                "entities": [
                    {"name": "ALICE", "type": "PERSON", "description": "Leads LabX."},
                    {"name": "BOB", "type": "PERSON", "description": "Engineer at LabX."},
                    {"name": "LABX", "type": "ORGANIZATION", "description": "Research lab."},
                ],
                "relationships": [
                    {"source": "ALICE", "target": "LABX", "description": "Leads.", "strength": 9},
                    {"source": "BOB", "target": "LABX", "description": "Works at.", "strength": 8},
                ],
            }
        )

    llm = CachedLLM(
        "http://fake/v1", "none", "mock", tmp_path / "cache", client=MockClient(handler)
    )
    cfg = load_config()
    cfg.extraction.max_gleanings = 1
    run_dir = tmp_path / "run"

    res = run_index(corpus, run_dir, llm, cfg)
    assert res["graph"]["n_nodes"] == 3
    assert res["graph"]["n_edges"] == 2
    assert res["reports"]["n_reports"] >= 1
    assert res["reports"]["n_fallbacks"] == 0
    for marker in ("ingest", "chunk", "extract", "graph", "cluster", "report"):
        assert (run_dir / f"{marker}.done").exists()
