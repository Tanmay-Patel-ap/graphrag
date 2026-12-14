"""Disk-cached OpenAI-compatible LLM client."""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential


def strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s.strip())
    return s.strip()


class CachedLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        cache_dir: str | Path,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        client: Any = None,
        log_path: str | Path | None = None,
    ) -> None:
        if client is None:
            try:
                import truststore

                truststore.inject_into_ssl()
            except ImportError:
                pass
        self.client = client or OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path) if log_path else None
        self.stats = {"calls": 0, "hits": 0, "tok_in": 0, "tok_out": 0}

    @classmethod
    def from_config(cls, cfg: Any, log_path: str | Path | None = None) -> "CachedLLM":
        c = cfg.llm
        return cls(
            c.base_url,
            c.api_key,
            c.model,
            c.cache_dir,
            temperature=c.temperature,
            max_tokens=c.max_tokens,
            log_path=log_path,
        )

    def _key(self, messages: list[dict[str, str]], extra: dict[str, Any]) -> str:
        blob = json.dumps(
            {
                "m": self.model,
                "msgs": messages,
                "t": self.temperature,
                "mx": self.max_tokens,
                "x": extra,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(min=1, max=30), reraise=True)
    def _remote(self, messages: list[dict[str, str]], json_mode: bool) -> tuple[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kw)
        return resp.choices[0].message.content or "", getattr(resp, "usage", None)

    def _log(self, key: str, hit: bool, dt: float, tok_in: int, tok_out: int) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "key": key,
            "model": self.model,
            "hit": hit,
            "s": round(dt, 3),
            "in": tok_in,
            "out": tok_out,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False, **extra: Any) -> str:
        key = self._key(messages, {"json": json_mode, **extra})
        path = self.cache / key[:2] / f"{key}.json"
        if path.exists():
            self.stats["hits"] += 1
            self._log(key, True, 0.0, 0, 0)
            return json.loads(path.read_text(encoding="utf-8"))["out"]

        t0 = time.perf_counter()
        out, usage = self._remote(messages, json_mode)
        if not out.strip():
            raise ValueError("Empty LLM response; refusing to cache.")

        tok_in = getattr(usage, "prompt_tokens", 0) or 0
        tok_out = getattr(usage, "completion_tokens", 0) or 0
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"out": out, "tok_in": tok_in, "tok_out": tok_out}), encoding="utf-8"
        )
        self.stats["calls"] += 1
        self.stats["tok_in"] += tok_in
        self.stats["tok_out"] += tok_out
        self._log(key, False, time.perf_counter() - t0, tok_in, tok_out)
        return out

    def map(self, jobs: list[tuple[list[dict[str, str]], bool]], workers: int = 4) -> list[str]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda j: self.chat(j[0], json_mode=j[1]), jobs))
