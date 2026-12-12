import json
from types import SimpleNamespace

import pandas as pd

from graphrag.config import load_config
from graphrag.extract import extract_chunk, parse_extraction, run_extraction
from graphrag.llm import CachedLLM


class ScriptedClient:
    def __init__(self, handler):
        self.calls = 0
        self.handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        text = self.handler(kwargs["messages"], self.calls)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
        )


def test_parse_json_normalizes_and_drops_dangling():
    raw = """```json
    {
      "entities": [
        {"name": " 'open  ai' ", "type": "organization", "description": "AI lab"}
      ],
      "relationships": [
        {"source": "OPEN AI", "target": "GHOST", "description": "missing target", "strength": 5}
      ]
    }
    ```"""
    ext, dropped = parse_extraction(raw, fmt="json", drop_dangling=True)
    assert ext is not None
    assert ext.entities[0].name == "OPEN AI"
    assert ext.entities[0].type == "ORGANIZATION"
    assert ext.relationships == []
    assert dropped == 1

    ext_keep, dropped_keep = parse_extraction(raw, fmt="json", drop_dangling=False)
    assert len(ext_keep.relationships) == 1
    assert dropped_keep == 0


def test_parse_tuples_format():
    raw = (
        '("entity"<|>Acme Corp<|>organization<|>Builds tools.)##'
        '("entity"<|>Jane Doe<|>person<|>CEO.)##'
        '("relationship"<|>Jane Doe<|>Acme Corp<|>Leads Acme.<|>8)<|COMPLETE|>'
    )
    ext, dropped = parse_extraction(raw, fmt="tuples")
    assert ext is not None
    assert [e.name for e in ext.entities] == ["ACME CORP", "JANE DOE"]
    assert len(ext.relationships) == 1 and ext.relationships[0].strength == 8
    assert dropped == 0


def test_extract_chunk_retry_and_gleaning(tmp_path):
    replies = [
        "not json",
        json.dumps(
            {
                "entities": [{"name": "Alice", "type": "PERSON", "description": "Researcher"}],
                "relationships": [],
            }
        ),
        '{"missed": true}',
        json.dumps(
            {
                "entities": [{"name": "Bob", "type": "PERSON", "description": "Engineer"}],
                "relationships": [
                    {"source": "Alice", "target": "Bob", "description": "Colleagues", "strength": 7}
                ],
            }
        ),
        '{"missed": false}',
    ]
    it = iter(replies)
    client = ScriptedClient(lambda _m, _c: next(it))
    llm = CachedLLM("http://fake/v1", "none", "mock-3b", tmp_path / "cache", client=client)

    cfg = load_config()
    cfg.extraction.max_gleanings = 2
    ext, dropped = extract_chunk(llm, "Alice works with Bob.", cfg)

    assert ext is not None
    assert [e.name for e in ext.entities] == ["ALICE", "BOB"]
    assert len(ext.relationships) == 1
    assert dropped == 0
    assert client.calls == 5


def test_run_extraction_resumable_and_errors(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame(
        [
            {
                "chunk_id": "d__c0000",
                "doc_id": "d",
                "text": "good 0",
                "n_tokens": 2,
                "start_token": 0,
            },
            {
                "chunk_id": "d__c0001",
                "doc_id": "d",
                "text": "bad 1",
                "n_tokens": 2,
                "start_token": 2,
            },
            {
                "chunk_id": "d__c0002",
                "doc_id": "d",
                "text": "good 2",
                "n_tokens": 2,
                "start_token": 4,
            },
        ]
    ).to_parquet(run_dir / "text_units.parquet", index=False)

    def handler(msgs, _c):
        joined = "\n".join(m["content"] for m in msgs)
        if "bad 1" in joined:
            return "malformed"
        name = "E0" if "good 0" in joined else "E2"
        return json.dumps(
            {
                "entities": [{"name": name, "type": "EVENT", "description": "ok"}],
                "relationships": [],
            }
        )

    client = ScriptedClient(handler)
    llm = CachedLLM("http://fake/v1", "none", "mock-3b", tmp_path / "cache", client=client)
    cfg = load_config()
    cfg.extraction.max_gleanings = 0

    s1 = run_extraction(run_dir, llm, cfg, limit=2)
    assert s1["n_chunks"] == 2 and s1["n_ok"] == 1 and s1["n_failed"] == 1

    client.calls = 0
    s2 = run_extraction(run_dir, llm, cfg)
    assert client.calls == 1  # only d__c0002 ran on resume
    assert s2["n_chunks"] == 3 and s2["n_ok"] == 2 and s2["n_failed"] == 1
    assert len(pd.read_parquet(run_dir / "raw_entities.parquet")) == 2
    assert len((run_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert (run_dir / "extract.done").exists()
