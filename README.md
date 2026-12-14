# GraphRAG

From-scratch reimplementation and evaluation of **GraphRAG** (Edge et al., arXiv:2404.16130) framed by *Retrieval-Augmented Generation with Graphs* (Han et al., arXiv:2501.00309).

## Current Version (`v0.5`)

- **Core & LLM cache:** YAML configs (`configs/`), `tiktoken` chunking (`.txt`, `.md`, `.json`, `.jsonl`), and disk-cached OpenAI-compatible client (`CachedLLM`).
- **Graph indexing:** Resumable entity/relationship extraction with gleaning, graph merge + GraphML export, hierarchical Leiden clustering (`python-igraph`), and bottom-up community reports.
- **Query & baselines:** Global map-reduce (`global`), Vector RAG (`ss`: `bge-small` + FAISS), source-text map-reduce (`ts`), and citation provenance (`inspect`).
- **Evaluation:** Algorithm 1 question gen, order-randomized LLM judging, Claimify + `ROUGE-L` claim clustering, Wilcoxon/Holm/bootstrap stats, and blind human audit (`audit`).
- **Tooling:** `graphrag` CLI, `pytest` suite (`29` tests), `ruff` + `black`, and `Dockerfile`.

## Quickstart

**1. Setup & test:**

```bash
python build.py
```

**2. Run demo** *(uses `data/raw/` if present, or creates a built-in sample):*

```bash
python run.py
```

<details>
<summary>CLI & Docker commands</summary>

```bash
python run.py index data/raw runs/my_run
python run.py query runs/my_run "What are the main themes?"           # --mode global|ss|ts
python run.py evaluate runs/my_run --desc "Corpus description." --judge-config configs/judge_gemini.yaml
python run.py audit results/my_run_dev_audit.json
python run.py inspect runs/my_run "[Data: Reports (0)]"

docker build -t graphrag . && docker run --rm graphrag
```

</details>
