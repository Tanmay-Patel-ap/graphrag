"""Cross-platform setup, install, test, and lint script."""

import os
import subprocess
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(*args: str) -> None:
    subprocess.run([str(PY), *args], cwd=ROOT, check=True)


def main() -> None:
    if not PY.exists():
        venv.create(VENV, with_pip=True)
    _run("-m", "pip", "install", "-q", "-r", "requirements.txt", "-e", ".[dev,eval]")
    _run("-m", "pytest", "-q")
    _run("-m", "ruff", "check", "src", "tests", "scripts", "build.py", "run.py")
    print("Build succeeded.")


if __name__ == "__main__":
    main()
