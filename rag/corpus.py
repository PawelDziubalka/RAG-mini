"""Load the knowledge base: Markdown runbooks and resolved tickets (JSON Lines)."""
from __future__ import annotations

import json
import pathlib

from .chunking import Chunk, chunk_markdown

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def ticket_to_chunk(t: dict) -> Chunk:
    """A resolved ticket is short, so it stays one chunk: symptoms and resolution together."""
    text = (
        f"Ticket {t['id']}: {t['title']}\n\n"
        f"Service: {t['service']}. Priority: {t['priority']}. Related runbook: {t['runbook']}.\n"
        f"Problem: {t['description']}\n"
        f"Resolution: {t['resolution']}"
    )
    return Chunk(id=t["id"], source=t["id"], title=f"Ticket {t['id']}: {t['title']}", text=text)


def load_corpus(data_dir: pathlib.Path = DATA_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted((data_dir / "runbooks").glob("*.md")):
        chunks += chunk_markdown(path.name, path.read_text(encoding="utf-8"))
    for path in sorted((data_dir / "tickets").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunks.append(ticket_to_chunk(json.loads(line)))
    if not chunks:
        raise SystemExit(f"No documents found in {data_dir}")
    return chunks
