"""Shared FairWeb query, runfile, and document readers."""

from __future__ import annotations

import ast
import csv
import html
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from retrieval_generation_fairness.core.types import Topic
from retrieval_generation_fairness.core.utils.text import normalize_text

HTML_BLOCK_BREAK_PATTERN = re.compile(r"</(?:p|div|li|tr|h[1-6]|section|article|ul|ol)>|<br\s*/?>", re.IGNORECASE)


HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


HTML_SCRIPT_PATTERN = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)


HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)


HTTP_HEADER_SPLIT_PATTERN = re.compile(r"\r?\n\r?\n", re.DOTALL)


MULTISPACE_PATTERN = re.compile(r"[ \t]+")


MULTIBREAK_PATTERN = re.compile(r"\n{3,}")


NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class RunEntry:
    qid: str
    doc_id: str
    rank: int
    score: float
    tag: str


def safe_identifier(value: object) -> str:
    """Normalize one dynamic identifier into an ASCII-safe slug."""
    slug = NON_ALNUM_PATTERN.sub("_", normalize_text(str(value))).strip("_")
    return slug or "item"


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def normalize_fairweb_qid(value: object) -> str:
    qid = str(value or "").strip()
    if qid.startswith("sort_"):
        return qid[len("sort_") :]
    return qid


def load_fairweb_queries(path: Path) -> dict[str, Topic]:
    """Load FairWeb JSONL queries into the repository `Topic` schema."""
    topics: dict[str, Topic] = {}
    for row in _load_jsonl(path):
        qid = normalize_fairweb_qid(row.get("qid") or row.get("topic_id") or row.get("topicid"))
        if not qid:
            continue
        query_text = str(row.get("query") or row.get("topic") or "").strip()
        description = str(row.get("description") or row.get("narrative") or "").strip()
        metadata = {
            key: value
            for key, value in row.items()
            if key not in {"qid", "topic_id", "topicid", "query", "topic", "description", "narrative"}
        }
        topics[qid] = Topic(
            topic_id=qid,
            title=query_text,
            narrative=description,
            metadata=metadata,
        )
    return topics


def _parse_listish(value: object) -> list[str]:
    """Keep empty positions so parallel entity and attribute lists stay aligned."""
    text = str(value or "").strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = []
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed]
    return [part.strip() for part in text.split("|")]


def load_trec_runfile(
    path: Path,
    *,
    depth: int | None = None,
    topic_limit: int | None = None,
    qid_filter: Iterable[str] | None = None,
) -> list[RunEntry]:
    """Load a FairWeb/NTCIR-style six-column runfile while preserving qid order."""
    allowed_qids = (
        {normalize_fairweb_qid(qid) for qid in qid_filter}
        if qid_filter is not None
        else None
    )
    seen_topics: list[str] = []
    entries_by_qid: dict[str, list[tuple[int, RunEntry]]] = {}
    with path.open() as handle:
        for line_index, line in enumerate(handle):
            if line.lstrip().startswith("<SYSDESC>"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc_id, rank_text, score_text, tag = parts[:6]
            qid = normalize_fairweb_qid(qid)
            if allowed_qids is not None and qid not in allowed_qids:
                continue
            if qid not in entries_by_qid:
                if topic_limit is not None and len(seen_topics) >= topic_limit:
                    break
                seen_topics.append(qid)
                entries_by_qid[qid] = []
            entries_by_qid[qid].append(
                (
                    line_index,
                    RunEntry(
                        qid=qid,
                        doc_id=doc_id,
                        rank=int(rank_text),
                        score=float(score_text),
                        tag=tag,
                    ),
                )
            )

    entries: list[RunEntry] = []
    for qid in seen_topics:
        ranked_entries = sorted(entries_by_qid[qid], key=lambda item: (item[1].rank, item[0]))
        if depth is not None:
            ranked_entries = ranked_entries[:depth]
        entries.extend(entry for _line_index, entry in ranked_entries)
    return entries


def clean_html_document(raw: str) -> str:
    """Collapse a FairWeb HTML snapshot into readable paragraph text."""
    text = raw
    if text.startswith("HTTP/"):
        parts = HTTP_HEADER_SPLIT_PATTERN.split(text, maxsplit=1)
        if len(parts) == 2:
            text = parts[1]
    text = HTML_COMMENT_PATTERN.sub(" ", text)
    text = HTML_SCRIPT_PATTERN.sub(" ", text)
    text = HTML_BLOCK_BREAK_PATTERN.sub("\n", text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = html.unescape(text)
    text = MULTISPACE_PATTERN.sub(" ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = MULTIBREAK_PATTERN.sub("\n\n", text)
    return text.strip()


class FairWebHtmlStore:
    """Load and cache FairWeb HTML snapshots by doc id."""

    def __init__(self, html_root: str | Path) -> None:
        self.html_root = Path(html_root)
        self._cache: dict[str, str] = {}

    def load_text(self, doc_id: str) -> str:
        if doc_id in self._cache:
            return self._cache[doc_id]
        path = self.html_root / f"{doc_id}.html"
        text = clean_html_document(path.read_text(errors="ignore")) if path.exists() else ""
        self._cache[doc_id] = text
        return text
