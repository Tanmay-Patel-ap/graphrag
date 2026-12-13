"""Cross-platform zero-argument runner (or CLI forwarder)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SAMPLE = (
    "GraphRAG builds an entity knowledge graph from text chunks, detects hierarchical "
    "communities using the Leiden algorithm, and generates bottom-up community reports.\n\n"
    "At query time, map-reduce over community reports answers global sensemaking questions "
    "with far fewer tokens than summarizing all raw source chunks.\n"
)


def _cli(*args: str) -> None:
    subprocess.run([str(PY), "-m", "graphrag.cli", *args], cwd=ROOT, check=True)


def main() -> None:
    if not PY.exists():
        subprocess.run([sys.executable, str(ROOT / "build.py")], cwd=ROOT, check=True)

    if len(sys.argv) > 1:
        _cli(*sys.argv[1:])
        return

    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not any(raw_dir.iterdir()):
        (raw_dir / "sample.txt").write_text(SAMPLE, encoding="utf-8")

    out_dir = ROOT / "runs" / "demo"
    _cli("index", str(raw_dir), str(out_dir))
    _cli(
        "query",
        str(out_dir),
        "What are the main themes and entities in this corpus?",
        "--level",
        "0",
    )


if __name__ == "__main__":
    main()
