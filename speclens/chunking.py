from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FRONTMATTER_TITLE_RE = re.compile(r'^title:\s*["\']?(.+?)["\']?\s*$', re.MULTILINE)


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    heading_path: str
    content: str


def _strip_frontmatter(text: str, fallback_title: str) -> tuple[str, str]:
    if not text.startswith("---"):
        return fallback_title, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return fallback_title, text
    fm, body = parts[1], parts[2]
    match = FRONTMATTER_TITLE_RE.search(fm)
    title = match.group(1).strip() if match else fallback_title
    return title, body.lstrip()


def _split_oversized(text: str, max_chars: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    buf = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            # Hard-slice oversized paragraph/code block with overlap
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                pieces.append(para[start:end].strip())
                if end == len(para):
                    break
                start = max(end - overlap, start + 1)
            continue

        candidate = f"{buf}\n\n{para}" if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            pieces.append(buf)
            buf = para

    if buf:
        pieces.append(buf)
    return pieces


def chunk_markdown(
    text: str,
    doc_path: str,
    max_chars: int = 1800,
    overlap: int = 150,
    prepend_header: bool = False,
) -> list[ChunkDraft]:
    fallback_title = Path(doc_path).stem
    doc_title, body = _strip_frontmatter(text, fallback_title)

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = [(0, doc_title)]
    buf_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(buf_lines).strip()
        if content:
            path = " > ".join(h for _, h in heading_stack)
            sections.append((path, content))
        buf_lines.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            buf_lines.append(line)
            continue

        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buf_lines.append(line)
    flush()

    drafts: list[ChunkDraft] = []
    idx = 0
    for heading_path, sec_text in sections:
        for piece in _split_oversized(sec_text, max_chars=max_chars, overlap=overlap):
            content = f"{heading_path}\n\n{piece}" if prepend_header else piece
            drafts.append(ChunkDraft(chunk_index=idx, heading_path=heading_path, content=content))
            idx += 1
    return drafts