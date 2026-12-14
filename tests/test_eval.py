import json

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from graphrag.cli import app
from graphrag.config import load_config
from graphrag.eval.claims import count_claim_clusters, extract_claims, judge_claim_agreement
from graphrag.eval.judge import compute_audit_agreement, run_judging, sample_human_audit
from graphrag.eval.questions import dedup_by_embedding, generate_questions
from graphrag.eval.runner import run_evaluation
from graphrag.eval.stats import bootstrap_ci, holm_bonferroni, paired_wilcoxon, summarize_pairwise


def test_question_gen_dedup_and_splits(tmp_path, make_llm, fake_embedder):
    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "potential users" in txt:
            return json.dumps({"items": ["Analyst", "Manager"]})
        if "distinct tasks" in txt:
            return json.dumps({"items": ["Summarize themes"]})
        return json.dumps(
            {
                "items": [
                    "What are the main themes across the corpus?",
                    "What are the main themes across the corpus duplicate?",
                    "What growth trends appear across industries?",
                    "What policy risks are highlighted?",
                ]
            }
        )

    assert (
        len(
            dedup_by_embedding(
                ["Main theme A", "Main theme A duplicate", "Policy risk B"],
                threshold=0.9,
                embedder=fake_embedder,
            )
        )
        == 2
    )

    llm, _ = make_llm(handler)
    out = tmp_path / "q_v1.json"
    payload = generate_questions(
        "News articles from 2020-2023.",
        llm,
        load_config(),
        out_path=out,
        corpus_name="news",
        embedder=fake_embedder,
        k=2,
        n=1,
        m=2,
        dev_size=1,
    )
    assert out.exists() and payload["n_dev"] == 1
    assert payload["n_test"] == payload["n_total"] - 1 and payload["n_total"] >= 2


def test_judge_randomization_unswap_and_audit(make_llm):
    questions = [{"id": f"q{i}", "question": f"Question {i}?"} for i in range(6)]
    answers = {
        "ss": {q["id"]: "Short SS answer." for q in questions},
        "c0": {q["id"]: "Comprehensive C0 answer with details." for q in questions},
    }

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        a1 = txt.rsplit("<ANSWER_1>", 1)[1].split("</ANSWER_1>")[0]
        winner = 1 if "Comprehensive C0" in a1 else 2
        if "four criteria" in txt:
            return json.dumps(
                {
                    c: {"winner": winner if c != "directness" else 0, "reasoning": "ok"}
                    for c in ("comprehensiveness", "diversity", "empowerment", "directness")
                }
            )
        return json.dumps({"winner": winner, "reasoning": "ok"})

    llm, _ = make_llm(handler)
    cfg = load_config()
    cfg.eval.replicates = 2
    res = run_judging(questions, answers, [("ss", "c0")], llm, cfg, combined=True)
    assert res["order_a_first_rate"] == 0.5 and res["n_parse_failed"] == 0
    assert res["per_question"][("ss", "c0", "comprehensiveness")]["winrate_a"] == 0.0
    assert res["per_question"][("ss", "c0", "directness")]["winrate_a"] == 50.0

    audit = sample_human_audit(res["records"], answers, n=8, seed=42)
    raw = [x["_judge_raw_winner"] for x in audit]
    assert len(audit) == 8 and compute_audit_agreement(raw, raw) == {
        "n": 8,
        "agreement": 1.0,
        "kappa": 1.0,
    }


def test_claims_clustering_and_agreement(make_llm, fake_embedder):
    def handler(msgs, _c):
        if "<ANSWER>" in msgs[-1]["content"]:
            return json.dumps({"sentences": ["Alice founded LabX.", "Bob built the parser."]})
        return json.dumps(
            {
                "claims": [
                    "Alice founded LabX.",
                    "Bob built the parser in Python.",
                    "Bob built the parser in Python!",
                ]
            }
        )

    llm, _ = make_llm(handler)
    claims = extract_claims(
        "Alice founded LabX. Bob built the parser.", llm, load_config(), embedder=fake_embedder
    )
    assert len(claims) == 2
    assert count_claim_clusters(["Alice founded LabX.", "Quarterly solar output rose."], 0.6) == 2
    assert count_claim_clusters(["Alice founded LabX.", "Alice founded LabX today."], 0.6) == 1

    records = [
        {
            "question_id": "q0",
            "condition_a": "ss",
            "condition_b": "c0",
            "criterion": c,
            "score_a": 0.0,
        }
        for c in ("comprehensiveness", "diversity")
    ]
    per_item = {
        ("ss", "q0"): {"n_claims": 1, "clusters": {"0.6": 1}},
        ("c0", "q0"): {"n_claims": 4, "clusters": {"0.6": 3}},
    }
    agree = judge_claim_agreement(records, per_item, diversity_threshold=0.6)
    assert agree["comprehensiveness"]["agreement"] == 1.0
    assert agree["diversity"]["agreement"] == 1.0


def test_stats_wilcoxon_holm_bootstrap():
    a, b = np.array([100.0] * 20), np.array([0.0] * 20)
    assert bootstrap_ci(a, n_resamples=1000, seed=7) == (100.0, 100.0, 100.0)
    assert paired_wilcoxon(a, b)[1] < 0.001 and paired_wilcoxon(a, a)[1] == 1.0

    rej, adj = holm_bonferroni([0.001, 0.04, 0.8])
    assert rej == [True, False, False] and adj[0] < adj[1] < adj[2]

    rows = summarize_pairwise(
        {
            ("c0", "ss", "comprehensiveness"): {"scores_a": a.tolist(), "scores_b": b.tolist()},
            ("c0", "ts", "comprehensiveness"): {"scores_a": [50.0] * 20, "scores_b": [50.0] * 20},
        },
        n_resamples=500,
    )
    sig = {(r["condition_a"], r["condition_b"]): r["significant"] for r in rows}
    assert sig == {("c0", "ss"): True, ("c0", "ts"): False}


def test_e2e_evaluate_pipeline_mock(tmp_path, make_llm, fake_embedder):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pd.DataFrame(
        [
            {"chunk_id": "c0", "doc_id": "d0", "text": "Rocket propulsion research on Mars."},
            {"chunk_id": "c1", "doc_id": "d1", "text": "Ocean whale migration patterns."},
        ]
    ).to_parquet(run_dir / "text_units.parquet", index=False)
    pd.DataFrame(
        [{"community_id": 0, "level": 0, "text": "# Science\nRockets [Data: Entities (0)]."}]
    ).to_parquet(run_dir / "community_reports.parquet", index=False)

    q_path = tmp_path / "questions.json"
    q_path.write_text(
        json.dumps(
            {
                "questions": [
                    {"id": f"q{i}", "question": f"Theme {i}?", "split": "dev"} for i in range(2)
                ]
            }
        ),
        encoding="utf-8",
    )

    def handler(msgs, _c):
        txt = msgs[-1]["content"]
        if "four criteria" in txt:
            return json.dumps(
                {
                    c: {"winner": 2, "reasoning": "more detailed"}
                    for c in ("comprehensiveness", "diversity", "empowerment", "directness")
                }
            )
        if "<ANSWER>" in txt:
            return json.dumps({"sentences": ["Rockets explore Mars."]})
        if "atomic factual claims" in txt:
            return json.dumps({"claims": ["Rockets explore Mars."]})
        if "<REPORTS>" in txt or ("<SOURCES>" in txt and "score" in txt):
            return json.dumps({"answer": "Detailed C0/TS finding.", "score": 80})
        return "Synthesized detailed answer."

    llm, _ = make_llm(handler)
    cfg = load_config()
    cfg.eval.replicates, cfg.eval.bootstrap_samples = 2, 200
    out_path = tmp_path / "results.json"

    res = run_evaluation(
        run_dir,
        q_path,
        out_path,
        cfg,
        llm,
        conditions=["ss", "ts", "c0"],
        split="dev",
        embedder=fake_embedder,
    )
    assert out_path.exists() and (tmp_path / "results_audit.json").exists()
    assert (run_dir / "eval_answers_dev.json").exists()
    assert res["n_questions"] == 2 and res["order_a_first_rate"] == 0.5
    assert set(res["claims"]) == {"ss", "ts", "c0"} and len(res["pairwise"]) == 8


def test_cli_evaluate_missing_questions_requires_desc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "runs" / "toy"
    run_dir.mkdir(parents=True)
    res = CliRunner().invoke(app, ["evaluate", str(run_dir)])
    assert res.exit_code != 0 and "--desc" in res.output
