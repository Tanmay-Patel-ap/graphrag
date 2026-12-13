# GraphRAG

From-scratch reimplementation and evaluation of **GraphRAG** (Edge et al., arXiv:2404.16130) framed by *Retrieval-Augmented Generation with Graphs* (Han et al., arXiv:2501.00309).

## Current Version

- **Config & tokens:** YAML config overrides and `tiktoken` token counting.
- **Cached LLM client:** OpenAI-compatible wrapper with SHA-256 disk cache, retries, and token logging.
- **Ingest & chunk:** Loads `.txt`, `.md`, `.json`, and `.jsonl` files into overlapping token chunks (`Parquet`).
- **Entity & relationship extraction:** Validated JSON/tuple extraction with gleaning rounds, name normalization, dangling-edge filtering, and resumable checkpoints.
- **Knowledge graph & clustering:** Entity/edge aggregation, LLM description summarization, GraphML export, and hierarchical Leiden communities across levels.
- **Community reports:** Bottom-up degree-prioritized community summaries (`Parquet`) with token-budgeted sub-report substitution and fallback handling.
- **CLI, scripts & tests:** `graphrag` CLI (`ingest`, `chunk`, `extract`, `graph`, `cluster`, `report`, `index`), corpus prep scripts (`scripts/`), `pytest` suite, and `Dockerfile`.

## Quickstart

**1. Setup & verify** *(works on Windows, Linux, and macOS):*

```bash
python build.py
```

**2. Add your data** *(optional — if `data/raw/` is empty, a built-in sample is created automatically):*

- Drop files into `data/raw/` (nested folders supported). Supported formats: `.txt`, `.md`, `.json`, or `.jsonl` (JSON records should contain a `"text"` or `"body"` field).

**3. Run pipeline** *(auto-builds if needed and runs full indexing `ingest → chunk → extract → graph → cluster → report` into `runs/demo/`):*

```bash
python run.py
```

<details>
<summary>Optional: custom CLI arguments & Docker</summary>

```bash
python run.py ingest path/to/corpus runs/my_run
python run.py chunk runs/my_run --size 600 --overlap 100

docker build -t graphrag . && docker run --rm graphrag
```

</details>
