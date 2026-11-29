"""Heading-aware chunking of Markdown runbooks.

Each section under a heading becomes one chunk. The chunk text starts with the
heading path ("Runbook title > Section > Subsection"), so a chunk still makes
sense on its own after retrieval. Sections longer than ``max_chars`` are split
on blank lines (paragraphs), never in the middle of a paragraph.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str       # unique, e.g. "backup-restore.md#restore-to-a-point-in-time"
    source: str   # document the chunk comes from, e.g. "backup-restore.md" or "INC-1006"
    title: str    # human-readable heading path
    text: str     # what gets embedded, indexed and shown to the model


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _split_long(body: str, max_chars: int) -> list[str]:
    """Group paragraphs into pieces of at most max_chars (a single longer paragraph stays whole)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) + 2 > max_chars:
            pieces.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        pieces.append(current)
    return pieces


def chunk_markdown(source: str, text: str, max_chars: int = 1200) -> list[Chunk]:
    """Split a Markdown document into one chunk per section."""
    sections: list[tuple[list[str], list[str]]] = []  # (heading path, body lines)
    path: list[tuple[int, str]] = []                  # stack of (level, heading)
    body: list[str] = []
    in_code = False

    def flush():
        if any(line.strip() for line in body):
            sections.append(([h for _, h in path], body.copy()))
        body.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code          # never treat "# comment" inside code as a heading
        m = None if in_code else HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, m.group(2)))
        else:
            body.append(line)
    flush()

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for headings, lines in sections:
        title = " > ".join(headings) or source
        anchor = slugify(headings[-1]) if len(headings) > 1 else "intro"
        for piece in _split_long("\n".join(lines).strip(), max_chars):
            n = seen.get(anchor, 0)
            seen[anchor] = n + 1
            chunk_id = f"{source}#{anchor}" + (f"-{n + 1}" if n else "")
            chunks.append(Chunk(id=chunk_id, source=source, title=title,
                                text=f"{title}\n\n{piece}"))
    return chunks
