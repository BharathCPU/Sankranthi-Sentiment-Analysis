"""Small deterministic HTML text cleanup helpers."""

from __future__ import annotations

import re
from bs4 import BeautifulSoup


def clean_html(html: str, max_chars: int = 20_000) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(["script", "style", "noscript", "svg"]):
        node.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    return text[:max_chars]
