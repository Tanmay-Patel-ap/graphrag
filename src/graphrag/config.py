"""YAML config loader and stage completion markers."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _ns(obj: Any) -> Any:
    return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()}) if isinstance(obj, dict) else obj


def load_config(
    override: str | Path | None = None, base: str | Path = "configs/base.yaml"
) -> SimpleNamespace:
    data = yaml.safe_load(Path(base).read_text(encoding="utf-8")) or {}
    if override:
        extra = yaml.safe_load(Path(override).read_text(encoding="utf-8")) or {}
        data = _merge(data, extra)
    return _ns(data)


_PROMPTS = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    return (_PROMPTS / name).read_text(encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_done(run_dir: Path, stage: str, **counts: Any) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{stage}.done").write_text(json.dumps(counts, indent=2), encoding="utf-8")
