from rag.chunking import chunk_markdown

DOC = """# Backups

Intro paragraph.

## Restore

Step one.

### From snapshot

Use the snapshot.

```bash
# this is a comment, not a heading
backupctl restore
```

## Retention

Thirty days.
"""


def test_one_chunk_per_section_with_heading_path():
    chunks = chunk_markdown("backup.md", DOC)
    assert [c.id for c in chunks] == [
        "backup.md#intro", "backup.md#restore", "backup.md#from-snapshot", "backup.md#retention"]
    snap = chunks[2]
    assert snap.title == "Backups > Restore > From snapshot"
    assert snap.text.startswith("Backups > Restore > From snapshot\n\n")
    assert "# this is a comment" in snap.text          # code block kept whole
    assert all(c.source == "backup.md" for c in chunks)


def test_sibling_heading_replaces_previous_level():
    chunks = chunk_markdown("backup.md", DOC)
    assert chunks[3].title == "Backups > Retention"


def test_long_section_split_on_paragraphs_with_unique_ids():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 40 + "END" for i in range(6))
    chunks = chunk_markdown("long.md", f"# Title\n\n## Big\n\n{body}\n", max_chars=500)
    assert len(chunks) > 1
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.text.startswith("Title > Big") for c in chunks)
    for c in chunks:                                   # no paragraph cut in the middle
        assert c.text.count("Paragraph") == c.text.count("END")


def test_empty_sections_are_skipped():
    chunks = chunk_markdown("x.md", "# Title\n\n## Empty\n\n## Full\n\nText.\n")
    assert [c.id for c in chunks] == ["x.md#full"]
