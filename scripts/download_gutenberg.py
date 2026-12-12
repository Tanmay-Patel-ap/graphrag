"""Download a Project Gutenberg text and strip header/footer boilerplate."""

import re
import sys
import urllib.request
from pathlib import Path

from graphrag.tokens import n_tokens

DEFAULT_URL = "https://www.gutenberg.org/cache/epub/24022/pg24022.txt"


def strip_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*", text)
    end = re.search(r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*", text)
    lo = start.end() if start else 0
    hi = end.start() if end else len(text)
    return text[lo:hi].strip()


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/raw/christmas_carol.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="replace")
    clean = strip_gutenberg(raw)
    out.write_text(clean, encoding="utf-8")
    print(f"Saved {out} ({n_tokens(clean):,} tokens)")


if __name__ == "__main__":
    main()
