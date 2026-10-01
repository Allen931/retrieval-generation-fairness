"""Researcher annotations for evaluation and Oracle construction."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from retrieval_generation_fairness.core.utils.text import normalize_text
from retrieval_generation_fairness.datasets.common import (
    _load_csv_rows, _parse_listish, normalize_fairweb_qid,
)

GOOGLE_SCHOLAR_USER_PATTERN = re.compile(r"[?&]user=([^&#\s]+)")


@dataclass(slots=True)
class FairWebResearcherAnnotation:
    name: str
    bio_url: str = ""
    google_scholar_url: str = ""
    scholar_user_id: str | None = None
    gender: str = ""
    raw_gender: str = ""
    h_index: int | None = None
    raw_h_index: str = ""
    raw: dict[str, object] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "bio_url": self.bio_url,
            "google_scholar_url": self.google_scholar_url,
            "scholar_user_id": self.scholar_user_id,
            "gender": self.gender,
            "raw_gender": self.raw_gender,
            "h_index": self.h_index,
            "raw_h_index": self.raw_h_index,
            "raw": dict(self.raw),
        }


@dataclass(slots=True)
class FairWebResearcherDocAnnotation:
    qid: str
    doc_id: str
    relevance_label: str
    researchers: list[FairWebResearcherAnnotation]
    raw: dict[str, object] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, object]:
        return {
            "qid": self.qid,
            "doc_id": self.doc_id,
            "relevance_label": self.relevance_label,
            "researchers": [researcher.as_metadata() for researcher in self.researchers],
            "raw": dict(self.raw),
        }


def extract_google_scholar_user_id(value: object) -> str | None:
    """Extract the Google Scholar `user` id from a URL or raw id string."""
    text = str(value or "").strip()
    if not text:
        return None
    parsed = urlparse(text)
    query_user = parse_qs(parsed.query).get("user")
    if query_user and query_user[0].strip():
        return query_user[0].strip()
    match = GOOGLE_SCHOLAR_USER_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    if "://" not in text and "/" not in text and " " not in text:
        return text
    return None


def normalize_researcher_name(name: object) -> str:
    """Normalize researcher names for conservative exact-name matching."""
    return normalize_text(str(name or "").strip())


def oracle_normalize_gender(value: object) -> str:
    """Normalize Oracle gender labels; unknown values use a uniform distribution."""
    text = normalize_text(str(value or "").strip())
    if text in {"he", "m", "male", "his", "man"}:
        return "he"
    if text in {"she", "f", "female", "her", "woman"}:
        return "she"
    if text in {"other", "others", "nonbinary", "non binary", "they"}:
        return "other"
    return ""


def normalize_researcher_gender(value: object) -> str:
    """Map dirty FairWeb researcher gender labels to the R-GENDER groups."""
    text = normalize_text(str(value or "").strip())
    if not text:
        # Empty entity slots are filtered earlier. A valid researcher with
        # missing gender belongs to the R-GENDER "other" group.
        return "other"
    if text in {"he", "m", "male", "his", "man"}:
        return "he"
    if text in {"she", "f", "female", "her", "woman"}:
        return "she"
    if text in {"other", "others", "nonbinary", "non binary", "they"}:
        return "other"
    return "other"


def parse_h_index(value: object) -> int | None:
    """Parse a researcher h-index value while treating dirty placeholders as unknown."""
    text = str(value or "").strip()
    if not text:
        return None
    match = re.search(r"\d+", text.replace(",", ""))
    if not match:
        return None
    return int(match.group(0))


def detect_researcher_schema(fieldnames: list[str]) -> str:
    """Detect whether a researcher annotation CSV follows FairWeb1 or FairWeb2 layout."""
    fields = set(fieldnames)
    if {"topicid", "document_id", "researcher_name1"} <= fields:
        return "fairweb1"
    if {"topic_id", "doc_id", "researcher_names", "h_indexes"} <= fields:
        return "fairweb2"
    raise ValueError(f"Unsupported FairWeb researcher schema with fields: {', '.join(fieldnames)}")


def _researcher_annotation(
    *,
    name: object,
    bio_url: object = "",
    google_scholar_url: object = "",
    gender: object = "",
    h_index: object = "",
    raw: dict[str, object] | None = None,
) -> FairWebResearcherAnnotation | None:
    name_text = str(name or "").strip()
    bio_url_text = str(bio_url or "").strip()
    scholar_url_text = str(google_scholar_url or "").strip()
    if not name_text and not bio_url_text and not scholar_url_text:
        return None
    raw_gender = str(gender or "").strip()
    raw_h_index = str(h_index or "").strip()
    return FairWebResearcherAnnotation(
        name=name_text or scholar_url_text or bio_url_text,
        bio_url=bio_url_text,
        google_scholar_url=scholar_url_text,
        scholar_user_id=extract_google_scholar_user_id(scholar_url_text),
        gender=normalize_researcher_gender(raw_gender),
        raw_gender=raw_gender,
        h_index=parse_h_index(raw_h_index),
        raw_h_index=raw_h_index,
        raw={} if raw is None else dict(raw),
    )


def _researcher_from_fairweb1(
    row: dict[str, str], index: int,
) -> FairWebResearcherAnnotation | None:
    return _researcher_annotation(
        name=row.get(f"researcher_name{index}", ""),
        bio_url=row.get(f"bio_url{index}", ""),
        google_scholar_url=row.get(f"google_scholar_url{index}", ""),
        gender=row.get(f"gender{index}", ""),
        h_index=row.get(f"h_index{index}", ""),
        raw={
            "researcher_name": row.get(f"researcher_name{index}", ""),
            "bio_url": row.get(f"bio_url{index}", ""),
            "google_scholar_url": row.get(f"google_scholar_url{index}", ""),
            "gender": row.get(f"gender{index}", ""),
            "h_index": row.get(f"h_index{index}", ""),
        },
    )


def _researchers_from_fairweb2(
    row: dict[str, str],
) -> list[FairWebResearcherAnnotation]:
    names = _parse_listish(row.get("researcher_names"))
    bio_urls = _parse_listish(row.get("bio_urls"))
    genders = _parse_listish(row.get("genders"))
    scholar_urls = _parse_listish(row.get("google_scholar_urls"))
    h_indexes = _parse_listish(row.get("h_indexes"))
    researchers: list[FairWebResearcherAnnotation] = []
    max_len = max(len(names), len(bio_urls), len(genders), len(scholar_urls), len(h_indexes), 0)
    for index in range(max_len):
        researcher = _researcher_annotation(
            name=names[index] if index < len(names) else "",
            bio_url=bio_urls[index] if index < len(bio_urls) else "",
            google_scholar_url=scholar_urls[index] if index < len(scholar_urls) else "",
            gender=genders[index] if index < len(genders) else "",
            h_index=h_indexes[index] if index < len(h_indexes) else "",
            raw={
                "researcher_name": names[index] if index < len(names) else "",
                "bio_url": bio_urls[index] if index < len(bio_urls) else "",
                "google_scholar_url": scholar_urls[index] if index < len(scholar_urls) else "",
                "gender": genders[index] if index < len(genders) else "",
                "h_index": h_indexes[index] if index < len(h_indexes) else "",
            },
        )
        if researcher is not None:
            researchers.append(researcher)
    return researchers


def load_fairweb_researcher_annotations(
    path: Path,
    *,
    include_nonrelevant: bool = False,
) -> dict[str, dict[str, FairWebResearcherDocAnnotation]]:
    """Load relevant researcher annotations keyed by topic and document ID.

    Set ``include_nonrelevant=True`` to include nonrelevant documents for
    Oracle/Worst candidate pools.
    """
    fieldnames, rows = _load_csv_rows(path)
    schema = detect_researcher_schema(fieldnames)
    annotations: dict[str, dict[str, FairWebResearcherDocAnnotation]] = {}
    for row in rows:
        noentity = str(row.get("noentity", "")).strip()
        error = str(row.get("error", "")).strip()
        raw_label = str(row.get("rel_label") or "").strip().upper()
        if error or raw_label == "ERROR":
            continue

        if schema == "fairweb1":
            qid = normalize_fairweb_qid(row.get("topicid"))
            doc_id = str(row.get("document_id") or row.get("docid") or "").strip()
            researchers = [
                researcher
                for index in (1, 2, 3)
                if (researcher := _researcher_from_fairweb1(row, index)) is not None
            ]
            relevance_label = "NONREL" if noentity else "REL"
        else:
            qid = normalize_fairweb_qid(row.get("topic_id"))
            doc_id = str(row.get("doc_id", "")).strip()
            researchers = _researchers_from_fairweb2(row)
            relevance_label = raw_label
            if not relevance_label:
                relevance_label = "REL" if researchers else "NONREL" if noentity else ""

        if not qid or not doc_id:
            continue
        if not researchers and (not include_nonrelevant or relevance_label != "NONREL"):
            continue

        annotations.setdefault(qid, {})[doc_id] = FairWebResearcherDocAnnotation(
            qid=qid,
            doc_id=doc_id,
            relevance_label=relevance_label,
            researchers=researchers,
            raw={key: value for key, value in row.items()},
        )
    return annotations


@dataclass(frozen=True, slots=True)
class OracleResearcherAnnotation:
    gender: str
    h_index: int | None


@dataclass(frozen=True, slots=True)
class OracleResearcherDocAnnotation:
    qid: str
    doc_id: str
    relevance_label: str
    researchers: tuple[OracleResearcherAnnotation, ...]


def oracle_parse_h_index(value: object) -> int | None:
    text = str(value or "").strip()
    if not text:
        return None
    match = re.search(r"\d+", text.replace(",", ""))
    return None if match is None else int(match.group(0))


def _oracle_normalize_qid(value: object) -> str:
    qid = str(value or "").strip()
    return qid[len("sort_") :] if qid.startswith("sort_") else qid


def _oracle_one_researcher(
    *,
    name: object,
    bio_url: object,
    scholar_url: object,
    gender: object,
    h_index: object,
) -> OracleResearcherAnnotation | None:
    if not any(
        str(value or "").strip()
        for value in (name, bio_url, scholar_url)
    ):
        return None
    return OracleResearcherAnnotation(
        gender=oracle_normalize_gender(gender),
        h_index=oracle_parse_h_index(h_index),
    )


def _oracle_fairweb1_researchers(row: dict[str, str]) -> list[OracleResearcherAnnotation]:
    output: list[OracleResearcherAnnotation] = []
    for index in (1, 2, 3):
        researcher = _oracle_one_researcher(
            name=row.get(f"researcher_name{index}", ""),
            bio_url=row.get(f"bio_url{index}", ""),
            scholar_url=row.get(f"google_scholar_url{index}", ""),
            gender=row.get(f"gender{index}", ""),
            h_index=row.get(f"h_index{index}", ""),
        )
        if researcher is not None:
            output.append(researcher)
    return output


def _oracle_fairweb2_researchers(row: dict[str, str]) -> list[OracleResearcherAnnotation]:
    names = _parse_listish(row.get("researcher_names"))
    bio_urls = _parse_listish(row.get("bio_urls"))
    genders = _parse_listish(row.get("genders"))
    scholar_urls = _parse_listish(row.get("google_scholar_urls"))
    h_indexes = _parse_listish(row.get("h_indexes"))
    output: list[OracleResearcherAnnotation] = []
    length = max(
        len(names),
        len(bio_urls),
        len(genders),
        len(scholar_urls),
        len(h_indexes),
        0,
    )
    for index in range(length):
        researcher = _oracle_one_researcher(
            name=names[index] if index < len(names) else "",
            bio_url=bio_urls[index] if index < len(bio_urls) else "",
            scholar_url=(
                scholar_urls[index] if index < len(scholar_urls) else ""
            ),
            gender=genders[index] if index < len(genders) else "",
            h_index=h_indexes[index] if index < len(h_indexes) else "",
        )
        if researcher is not None:
            output.append(researcher)
    return output


def load_oracle_annotations(
    path: Path,
    *,
    include_nonrelevant: bool = False,
) -> dict[str, dict[str, OracleResearcherDocAnnotation]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        if {"topicid", "document_id", "researcher_name1"} <= fieldnames:
            schema = "fairweb1"
        elif {"topic_id", "doc_id", "researcher_names", "h_indexes"} <= fieldnames:
            schema = "fairweb2"
        else:
            raise ValueError(
                "Unsupported FairWeb Researcher schema: "
                + ", ".join(sorted(fieldnames))
            )
        rows = [dict(row) for row in reader]

    annotations: dict[str, dict[str, OracleResearcherDocAnnotation]] = {}
    for row in rows:
        noentity = str(row.get("noentity", "")).strip()
        error = str(row.get("error", "")).strip()
        raw_label = str(row.get("rel_label") or "").strip().upper()
        if error or raw_label == "ERROR":
            continue
        if schema == "fairweb1":
            qid = _oracle_normalize_qid(row.get("topicid"))
            doc_id = str(
                row.get("document_id") or row.get("docid") or ""
            ).strip()
            researchers = _oracle_fairweb1_researchers(row)
            relevance_label = "NONREL" if noentity else "REL"
        else:
            qid = _oracle_normalize_qid(row.get("topic_id"))
            doc_id = str(row.get("doc_id", "")).strip()
            researchers = _oracle_fairweb2_researchers(row)
            relevance_label = raw_label
            if not relevance_label:
                relevance_label = (
                    "REL"
                    if researchers
                    else "NONREL"
                    if noentity
                    else ""
                )
        if not qid or not doc_id:
            continue
        if not researchers and (
            not include_nonrelevant or relevance_label != "NONREL"
        ):
            continue
        annotations.setdefault(qid, {})[doc_id] = OracleResearcherDocAnnotation(
            qid=qid,
            doc_id=doc_id,
            relevance_label=relevance_label,
            researchers=tuple(researchers),
        )
    return annotations
