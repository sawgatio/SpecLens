from speclens.chunking import chunk_markdown


def test_heading_hierarchy_and_code_fence_ignored() -> None:
    fence = "`" * 3
    md = f"""---
title: Pod Lifecycle
---
Intro paragraph.

## Container States

{fence}bash
# Not a heading comment
kubectl get pods
{fence}

### CrashLoopBackOff
Details about backoff.
"""
    chunks = chunk_markdown(md, doc_path="pod-lifecycle.md", max_chars=500)
    paths = [c.heading_path for c in chunks]
    assert paths == [
        "Pod Lifecycle",
        "Pod Lifecycle > Container States",
        "Pod Lifecycle > Container States > CrashLoopBackOff",
    ]
    assert "# Not a heading comment" in chunks[1].content


def test_oversized_section_splits_under_bound() -> None:
    md = "# Big Doc\n\n" + "\n\n".join(["word " * 120 for _ in range(6)])
    chunks = chunk_markdown(md, doc_path="big.md", max_chars=700, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.content) <= 700 for c in chunks)