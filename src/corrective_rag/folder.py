"""A small built-in search: BM25 over the text files of a folder."""

import math
import re
from collections import Counter
from pathlib import Path

from .pipeline import Passage

SUFFIXES = {".md", ".rst", ".txt"}
_K1, _B = 1.5, 0.75  # the usual BM25 settings


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def chunks(text: str, size: int = 1000) -> list[tuple[int, str]]:
    """Join paragraphs up to ``size`` characters. Returns (first line, text)."""
    found: list[tuple[int, str]] = []
    current: list[str] = []
    start = 1
    for number, line in enumerate([*text.splitlines(), ""], 1):
        length = sum(map(len, current)) + len(line)
        heading = re.match(r"#{1,6}\s", line)
        if current and (heading or length > 4 * size or (not line.strip() and length >= size)):
            found.append((start, "\n".join(current).rstrip()))
            current = []
        if line.strip() or current:
            if not current:
                start = number
            current.append(line)
    if current:
        found.append((start, "\n".join(current).rstrip()))
    return found


class FolderSearch:
    """Call it with a query and a limit, like any other search function."""

    def __init__(self, folder: str | Path) -> None:
        root = Path(folder)
        if not root.is_dir():
            raise ValueError(f"not a folder: {folder}")
        self.passages = []
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root)
            if path.suffix.lower() not in SUFFIXES or not path.is_file() or any(p.startswith(".") for p in name.parts):
                continue
            text = path.read_text("utf-8", errors="replace")
            self.passages += [Passage(f"{name.as_posix()}:{line}", chunk) for line, chunk in chunks(text)]
        if not self.passages:
            raise ValueError(f"no text in {', '.join(sorted(SUFFIXES))} files in {folder}")
        self._counts = [Counter(words(f"{p.id} {p.text}")) for p in self.passages]
        self._files = Counter(word for count in self._counts for word in count)
        self._average = sum(count.total() for count in self._counts) / len(self._counts)

    def __call__(self, query: str, limit: int) -> list[Passage]:
        scored = []
        wanted = set(words(query)) & self._files.keys()
        for number, count in enumerate(self._counts):
            length = _K1 * (1 - _B + _B * count.total() / self._average)
            score = sum(
                math.log(1 + (len(self._counts) - self._files[word] + 0.5) / (self._files[word] + 0.5))
                * count[word] * (_K1 + 1) / (count[word] + length)
                for word in wanted & count.keys()
            )  # fmt: skip
            if score > 0:
                scored.append((-score, number))
        return [self.passages[number] for _, number in sorted(scored)[:limit]]
