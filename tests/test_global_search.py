import json
from types import SimpleNamespace

import pandas as pd

from graphrag.config import load_config
from graphrag.index import run_index
from graphrag.llm import CachedLLM
from graphrag.query.global_search import global_search, pack_texts
from graphrag.reports import inspect_reports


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
            usage=SimpleNamespace(prompt_tokens=25, completion_tokens=15),
        )


def test_pack_texts_respects_budget():
    texts = ["hello world " * 10, "second batch " * 10, "third batch " * 10]
    batches = pack_texts(texts, budget=30)
    assert len(batches) == 3
    assert pack_texts(["oversized " * 50], budget=10) == [["oversized " * 50]]


def test_global_search_map_filter_sort_reduce(tmp_path):
    reports = [
        {"community_id": 0, "level": 0, "text": "# Alpha\n" + ("topic alpha " * 35)},
        {"community_id": 1, "level": 0, "text": "# Beta\n" + ("topic beta " * 35)},
        {"community_id": 2, "level": 0, "text": "# Gamma\n" + ("topic gamma " * 35)},
    ]

    reduce_inputs = []

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "Analyst answers" in txt:
            reduce_inputs.append(txt)
            return "Final synthesis [Data: Reports (1, 2)]."
        if "Alpha" in txt:
            return json.dumps({"answer": "Irrelevant alpha.", "score": 0})
        if "Beta" in txt:
            return json.dumps({"answer": "Beta detail [Data: Reports (1)].", "score": 40})
        return json.dumps({"answer": "Gamma key point [Data: Reports (2)].", "score": 90})

    llm = CachedLLM(
        "http://fake/v1", "none", "mock", tmp_path / "cache", client=MockClient(handler)
    )
    cfg = load_config()
    cfg.query.level = 0
    cfg.query.context_tokens = 120  # forces 1 report per map batch

    res = global_search("What are key points?", reports, llm, cfg)
    assert res["n_reports"] == 3
    assert res["n_map_calls"] == 3
    assert res["n_kept"] == 2
    assert "Final synthesis" in res["answer"]
    assert reduce_inputs[0].index("Gamma key point") < reduce_inputs[0].index("Beta detail")


def test_global_search_all_zero_scores_skips_reduce(tmp_path):
    reports = [{"community_id": 0, "level": 0, "text": "Unrelated topic."}]
    client = MockClient(lambda _m, _c: json.dumps({"answer": "None", "score": 0}))
    llm = CachedLLM("http://fake/v1", "none", "mock", tmp_path / "cache", client=client)
    cfg = load_config()
    cfg.query.level = 0

    res = global_search("Anything?", reports, llm, cfg)
    assert client.calls == 1
    assert res["n_kept"] == 0
    assert "Insufficient information" in res["answer"]


def test_global_search_missing_score_key_recovers(tmp_path):
    reports = [{"community_id": 0, "level": 0, "text": "Alpha news."}]

    def handler(msgs, _c):
        if "Analyst answers" in msgs[-1]["content"]:
            return "Alpha summary [Data: Reports (0)]."
        return json.dumps({"answer": "Alpha covers news. The overall score is 75."})

    llm = CachedLLM(
        "http://fake/v1", "none", "mock", tmp_path / "cache", client=MockClient(handler)
    )
    cfg = load_config()
    cfg.query.level = 0
    res = global_search("Themes?", reports, llm, cfg)
    assert res["n_kept"] == 1
    assert "Alpha summary" in res["answer"]


def test_e2e_mock_index_global_search_and_inspect(tmp_path):
    corpus = tmp_path / "toy.txt"
    corpus.write_text(
        "Paragraph one: Alice founded LabX in London.\n\n"
        "Paragraph two: Bob joined LabX to build GraphRAG.\n\n"
        "Paragraph three: LabX published open benchmarks.",
        encoding="utf-8",
    )

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "Analyst answers" in txt:
            return "LabX builds GraphRAG with Alice and Bob [Data: Reports (0)]."
        if "<REPORTS>" in txt:
            return json.dumps({"answer": "LabX builds GraphRAG [Data: Reports (0)].", "score": 85})
        if '"findings"' in txt:
            return json.dumps(
                {
                    "title": "LabX Team",
                    "summary": "Alice and Bob at LabX.",
                    "rating": 8.0,
                    "rating_explanation": "Core team.",
                    "findings": [
                        {"summary": "Team", "explanation": "Grounded [Data: Entities (0)]"}
                    ],
                }
            )
        if "missed" in txt:
            return '{"missed": false}'
        if "Combine these descriptions" in txt:
            return "Combined."
        return json.dumps(
            {
                "entities": [
                    {"name": "ALICE", "type": "PERSON", "description": "Founder of LabX."},
                    {"name": "BOB", "type": "PERSON", "description": "Builder at LabX."},
                    {"name": "LABX", "type": "ORGANIZATION", "description": "Research lab."},
                ],
                "relationships": [
                    {"source": "ALICE", "target": "LABX", "description": "Founded.", "strength": 9},
                    {"source": "BOB", "target": "LABX", "description": "Joined.", "strength": 8},
                ],
            }
        )

    llm = CachedLLM(
        "http://fake/v1", "none", "mock", tmp_path / "cache", client=MockClient(handler)
    )
    cfg = load_config()
    run_dir = tmp_path / "run"

    idx = run_index(corpus, run_dir, llm, cfg)
    assert idx["reports"]["n_reports"] >= 1

    reports_df = pd.read_parquet(run_dir / "community_reports.parquet")
    ans = global_search("What does LabX do?", reports_df, llm, cfg, level=0)
    assert "[Data: Reports (0)]" in ans["answer"]

    inspected = inspect_reports(run_dir, [0])
    assert len(inspected) == 1
    assert {e["name"] for e in inspected[0]["entities"]} == {"ALICE", "BOB", "LABX"}
    assert len(inspected[0]["chunks"]) >= 1
