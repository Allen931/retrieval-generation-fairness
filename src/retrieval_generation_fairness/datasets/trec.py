"""TREC Fair Ranking topics, runfiles, corpus, and fairness labels.

Experiment readers retain relevance judgments and document metadata. Oracle
readers normalize inputs for linear ranking construction.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from retrieval_generation_fairness.core.types import Topic
from retrieval_generation_fairness.core.utils.groups import normalize_distribution

SUBCONTINENT_ORDER = (
    "Northern America",
    "Central America",
    "Caribbean",
    "South America",
    "Northern Europe",
    "Western Europe",
    "Southern Europe",
    "Eastern Europe",
    "Northern Africa",
    "Western Africa",
    "Middle Africa",
    "Eastern Africa",
    "Southern Africa",
    "Western Asia",
    "Central Asia",
    "Southern Asia",
    "Eastern Asia",
    "South-eastern Asia",
    "Australia and New Zealand",
    "Melanesia",
    "Micronesia",
    "Polynesia",
    "Antarctica",
)


GENDER_ORDER = ("man", "woman", "non-binary", "unknown")


TREC_FAIR_GROUP_VECTOR_KEYS = (
    "group_vector_page_geo",
    "group_vector_gender",
)


@dataclass(frozen=True, slots=True)
class TrecRunEntry:
    """One row from a TREC Fair Ranking Task 1 participant runfile."""

    qid: str
    doc_id: str
    rank: int
    score: float | None
    tag: str
    line_number: int


@dataclass(frozen=True, slots=True)
class TrecFairDocument:
    """One article/document record ready to become a retrieval chunk."""

    doc_id: str
    text: str
    metadata: dict[str, object]


def _clean_identifier(value: object) -> str:
    """Normalize an external topic/document/run identifier into a non-empty string candidate."""
    return str(value or "").strip()


def _open_text(path: Path):
    """Open plain text or gzip-compressed text using UTF-8-compatible text mode."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open()


def _json_loads_mapping(text: str, *, path: Path) -> dict[str, object]:
    """Parse one JSON object and fail with a path-specific error when it is malformed."""
    row = json.loads(text)
    if not isinstance(row, dict):
        raise ValueError(f"Expected JSON object rows in {path}")
    return row


def _iter_json_records(path: Path) -> Iterator[dict[str, object]]:
    """Yield JSON records from JSONL, gzip JSONL, or a small JSON array/object file."""
    with _open_text(path) as handle:
        first_nonempty = ""
        buffered_lines: list[str] = []
        for line in handle:
            if not line.strip():
                continue
            first_nonempty = line.lstrip()[:1]
            buffered_lines.append(line)
            break
        if not buffered_lines:
            return
        if first_nonempty in {"[", "{"} and not buffered_lines[0].rstrip().endswith("}"):
            buffered_lines.extend(handle.readlines())
            parsed = json.loads("".join(buffered_lines))
            if isinstance(parsed, list):
                for row in parsed:
                    if isinstance(row, dict):
                        yield row
                return
            if isinstance(parsed, dict):
                for row in _records_from_json_object(parsed):
                    yield row
                return
            raise ValueError(f"Unsupported JSON structure in {path}")
        yield _json_loads_mapping(buffered_lines[0], path=path)
        for line in handle:
            if line.strip():
                yield _json_loads_mapping(line, path=path)


def _records_from_json_object(data: dict[str, object]) -> Iterator[dict[str, object]]:
    """Yield row dictionaries from either a normal object or a pandas-column JSON object."""
    if all(isinstance(value, dict) for value in data.values()):
        row_keys = sorted({key for column in data.values() if isinstance(column, dict) for key in column}, key=str)
        for row_key in row_keys:
            yield {
                column_name: column.get(row_key)
                for column_name, column in data.items()
                if isinstance(column, dict)
            }
        return
    yield data


def _iter_csv_records(path: Path) -> Iterator[dict[str, object]]:
    """Yield dictionaries from a CSV file while preserving header names."""
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            yield dict(row)


def _iter_tabular_records(path: Path) -> Iterator[dict[str, object]]:
    """Dispatch a path to the lightweight structured-record reader used by this adapter."""
    suffixes = {suffix.lower() for suffix in path.suffixes}
    if ".csv" in suffixes:
        yield from _iter_csv_records(path)
        return
    yield from _iter_json_records(path)


def _coerce_float(value: object, *, default: float = 0.0) -> float:
    """Convert a possibly dirty numeric value into a float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_distribution_file(path: Path) -> dict[str, float]:
    """Load a JSON or CSV distribution file into normalized probability weights."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            rows = csv.DictReader(handle)
            return normalize_distribution({str(row["group"]): float(row["weight"]) for row in rows})
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Distribution file must be a JSON object: {path}")
    return normalize_distribution({str(key): float(value) for key, value in raw.items()})


def _topic_from_row(row: Mapping[str, object]) -> Topic:
    """Convert one prepared TREC topic row into the repository `Topic` schema."""
    topic_id = _clean_identifier(row.get("topic_id") or row.get("qid") or row.get("id"))
    if not topic_id:
        raise ValueError(f"Topic row is missing topic_id/qid/id: {row}")
    title = _clean_identifier(row.get("title") or row.get("query") or row.get("topic") or topic_id)
    narrative = _clean_identifier(row.get("narrative") or row.get("description") or "")
    metadata = {
        str(key): value
        for key, value in row.items()
        if key not in {"topic_id", "qid", "id", "title", "query", "topic", "narrative", "description"}
    }
    if "relevance_by_doc_id" not in metadata:
        relevance = _relevance_by_doc_id_from_row(row)
        if relevance:
            metadata["relevance_by_doc_id"] = relevance
    if "judgments_by_doc_id" not in metadata:
        judgments = _judgments_by_doc_id_from_row(row)
        if judgments:
            metadata["judgments_by_doc_id"] = judgments
    return Topic(topic_id=topic_id, title=title, narrative=narrative, metadata=metadata)


def load_trec_fair_topics(path: str | Path, *, qrels_path: str | Path | None = None) -> dict[str, Topic]:
    """Load prepared TREC Fair Ranking topics and optionally merge qrels relevance."""
    topics: dict[str, Topic] = {}
    for row in _iter_tabular_records(Path(path)):
        topic = _topic_from_row(row)
        topics[topic.topic_id] = topic
    if qrels_path is None:
        return topics
    qrels = load_trec_qrels(qrels_path)
    for qid, judgments in qrels.items():
        topic = topics.setdefault(qid, Topic(topic_id=qid, title=qid))
        positive = {doc_id: score for doc_id, score in judgments.items() if score > 0.0}
        topic.metadata["relevance_by_doc_id"] = positive
        topic.metadata["judgments_by_doc_id"] = {doc_id: _ntcir_label(score) for doc_id, score in judgments.items()}
    return topics


def _doc_ids_from_sequence(raw: object) -> list[str]:
    """Read official TREC Fair JSON doc-id arrays as stable string ids."""
    if not isinstance(raw, list):
        return []
    return [_clean_identifier(value) for value in raw if _clean_identifier(value)]


def _relevance_by_doc_id_from_row(row: Mapping[str, object]) -> dict[str, float]:
    """Normalize official topic-qrels `rel_docs` arrays into positive relevance maps."""
    if isinstance(row.get("relevance_by_doc_id"), Mapping):
        return {
            str(doc_id): float(score)
            for doc_id, score in row["relevance_by_doc_id"].items()  # type: ignore[index,union-attr]
            if _coerce_float(score) > 0.0
        }
    if isinstance(row.get("relevance"), Mapping):
        return {
            str(doc_id): float(score)
            for doc_id, score in row["relevance"].items()  # type: ignore[index,union-attr]
            if _coerce_float(score) > 0.0
        }
    return {doc_id: 1.0 for doc_id in _doc_ids_from_sequence(row.get("rel_docs"))}


def _judgments_by_doc_id_from_row(row: Mapping[str, object]) -> dict[str, str]:
    """Normalize official `rel_docs`/`assessed_docs` topic-qrels into binary labels."""
    if isinstance(row.get("judgments_by_doc_id"), Mapping):
        return {
            str(doc_id): (
                "L1"
                if str(label).strip().upper() in {"L1", "L2", "REL"}
                else _ntcir_label(_coerce_float(label))
            )
            for doc_id, label in row["judgments_by_doc_id"].items()  # type: ignore[index,union-attr]
        }
    relevant = set(_doc_ids_from_sequence(row.get("rel_docs")))
    assessed = set(_doc_ids_from_sequence(row.get("assessed_docs")))
    if not relevant and not assessed:
        return {}
    judged = {doc_id: "L0" for doc_id in assessed}
    judged.update({doc_id: "L1" for doc_id in relevant})
    return judged


def _ntcir_label(score: float) -> str:
    """Map a numeric qrels score to the binary NTCIREVAL label used by this pipeline."""
    return "L1" if float(score) > 0.0 else "L0"


def load_trec_qrels(path: str | Path) -> dict[str, dict[str, float]]:
    """Load standard TREC qrels into ``qid -> doc_id -> relevance`` mappings."""
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    with Path(path).open() as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                raise ValueError(f"Malformed qrels line {line_number} in {path}: {line.rstrip()}")
            qid = parts[0]
            doc_id = parts[2] if len(parts) >= 4 else parts[1]
            score = parts[3] if len(parts) >= 4 else parts[2]
            qrels[qid][doc_id] = _coerce_float(score)
    return dict(qrels)


def load_trec_runfile(
    path: str | Path,
    *,
    depth: int | None = None,
    topic_limit: int | None = None,
    qid_filter: Iterable[str] | None = None,
) -> list[TrecRunEntry]:
    """Load an official TREC Fair Ranking Task 1 runfile.

    The official Task 1 format is a tab-separated file with a header and two
    columns: ``id`` and ``page_id``. Rank is implied by row order within each
    query. Standard six-column TREC run rows are also accepted.
    """
    allowed_qids = None if qid_filter is None else {_clean_identifier(qid) for qid in qid_filter}
    seen_qids: list[str] = []
    rows: list[TrecRunEntry] = []
    per_topic_count: dict[str, int] = defaultdict(int)
    run_path = Path(path)
    with _open_text(run_path) as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            lowered = [part.lower() for part in parts]
            if lowered[0] == "id":
                if len(lowered) >= 3 and lowered[1] in {"rep_number", "seq_no", "repeat_number"}:
                    raise ValueError(
                        f"{path} looks like a TREC Fair Ranking Task 2 runfile at line {line_number}; "
                        "this project is configured for Task 1, expected columns: id page_id"
                    )
                if len(lowered) >= 2 and lowered[1] in {"page_id", "pageid", "page-id"}:
                    continue
                raise ValueError(
                    f"Unexpected TREC Fair Ranking runfile header at line {line_number} in {path}: "
                    f"{stripped!r}; expected columns: id page_id"
                )
            if len(parts) >= 6:
                qid, _, doc_id, rank, score, tag = parts[:6]
                parsed_rank = int(float(rank))
                parsed_score: float | None = _coerce_float(score)
            elif len(parts) == 2:
                qid, doc_id = parts
                parsed_rank = per_topic_count[qid] + 1
                parsed_score = None
                tag = run_path.stem
            else:
                raise ValueError(
                    f"Malformed Task 1 runfile line {line_number} in {path}: {line.rstrip()}; "
                    "expected official columns id page_id, or a standard six-column TREC row"
                )
            if allowed_qids is not None and qid not in allowed_qids:
                continue
            if qid not in seen_qids:
                if topic_limit is not None and len(seen_qids) >= topic_limit:
                    continue
                seen_qids.append(qid)
            per_topic_count[qid] += 1
            if depth is not None and parsed_rank > depth:
                continue
            rows.append(
                TrecRunEntry(
                    qid=qid,
                    doc_id=doc_id,
                    rank=parsed_rank,
                    score=parsed_score,
                    tag=tag,
                    line_number=line_number,
                )
            )
    return rows


def _mapping_vector(raw: object) -> dict[str, float]:
    """Normalize a possibly empty group-vector object into a float mapping."""
    if not isinstance(raw, Mapping):
        return {}
    return normalize_distribution({str(key): float(value) for key, value in raw.items()})


def _binary_region_vector(raw: object) -> dict[str, float]:
    """Convert raw region labels/counts to a subcontinent probability distribution."""
    if isinstance(raw, Mapping):
        names = [str(name) for name, count in raw.items() if int(count) > 0 and str(name) in SUBCONTINENT_ORDER]
    elif isinstance(raw, list):
        names = [str(name) for name in raw if str(name) in SUBCONTINENT_ORDER]
    else:
        names = []
    unique_names = sorted(set(names))
    if not unique_names:
        return {}
    weight = 1.0 / len(unique_names)
    return {name: weight for name in unique_names}


def _binary_gender_vector(raw: object) -> dict[str, float]:
    """Convert raw gender annotations to the four coarse TREC gender groups."""
    values = [str(value).strip().lower() for value in raw] if isinstance(raw, list) else []
    mapped: list[str] = []
    for value in values:
        if value in {"male", "cisgender male", "man", "transgender male"}:
            mapped.append("man")
        elif value in {"female", "cisgender female", "woman", "transgender female"}:
            mapped.append("woman")
        elif value in {"non-binary", "nonbinary", "genderqueer"}:
            mapped.append("non-binary")
    if not mapped:
        mapped.append("unknown")
    unique_names = sorted(set(mapped), key=GENDER_ORDER.index)
    weight = 1.0 / len(unique_names)
    return {name: weight for name in unique_names}


def _label_metadata_from_row(row: Mapping[str, object]) -> dict[str, object]:
    """Normalize one raw/prepared fairness-label row into chunk metadata fields."""
    page_geo = _mapping_vector(row.get("group_vector_page_geo") or row.get("page_geo"))
    gender = _mapping_vector(row.get("group_vector_gender") or row.get("gender_vector") or row.get("gender"))
    if not page_geo:
        page_geo = _binary_region_vector(row.get("page_subcont_regions"))
    if not gender:
        gender = _binary_gender_vector(row.get("gender"))
    metadata: dict[str, object] = {
        "group_vector_page_geo": page_geo,
        "group_vector_gender": gender,
    }
    for key in ("pred_qual", "qual_cat", "num_sitelinks", "relative_pageviews"):
        if key in row:
            metadata[key] = row[key]
    return metadata


def _doc_id_from_row(row: Mapping[str, object]) -> str:
    """Extract the document id used to join corpus, labels, qrels, and runfiles."""
    doc_id = _clean_identifier(row.get("doc_id") or row.get("id") or row.get("page_id"))
    if not doc_id:
        raise ValueError(f"Document/label row is missing doc_id/id/page_id: {row}")
    return doc_id


def _document_from_row(row: Mapping[str, object]) -> TrecFairDocument:
    """Convert one corpus row to a TREC Fair document record."""
    doc_id = _doc_id_from_row(row)
    text = _clean_identifier(row.get("text") or row.get("plain") or row.get("contents") or "")
    metadata = dict(row.get("metadata")) if isinstance(row.get("metadata"), dict) else {}
    for key in ("title", "url"):
        if key in row and key not in metadata:
            metadata[key] = row[key]
    for key in TREC_FAIR_GROUP_VECTOR_KEYS:
        if key in row and key not in metadata:
            metadata[key] = row[key]
    return TrecFairDocument(doc_id=doc_id, text=text, metadata=metadata)


def load_trec_fair_label_vectors(
    path: str | Path,
    *,
    doc_ids: Iterable[str] | None = None,
) -> dict[str, dict[str, object]]:
    """Load fairness-label metadata from JSON, JSONL, or CSV."""
    label_path = Path(path)
    wanted = None if doc_ids is None else {_clean_identifier(doc_id) for doc_id in doc_ids}
    labels: dict[str, dict[str, object]] = {}
    for row in _iter_tabular_records(label_path):
        doc_id = _doc_id_from_row(row)
        if wanted is not None and doc_id not in wanted:
            continue
        labels[doc_id] = _label_metadata_from_row(row)
    return labels


def load_trec_fair_corpus(
    path: str | Path,
    *,
    doc_ids: Iterable[str] | None = None,
    labels_path: str | Path | None = None,
) -> dict[str, TrecFairDocument]:
    """Load only the TREC Fair corpus documents needed by the participant run."""
    wanted = None if doc_ids is None else {_clean_identifier(doc_id) for doc_id in doc_ids}
    labels = {} if labels_path is None else load_trec_fair_label_vectors(labels_path, doc_ids=wanted)
    documents: dict[str, TrecFairDocument] = {}
    for row in _iter_tabular_records(Path(path)):
        document = _document_from_row(row)
        if wanted is not None and document.doc_id not in wanted:
            continue
        metadata = {**document.metadata, **labels.get(document.doc_id, {})}
        documents[document.doc_id] = TrecFairDocument(
            doc_id=document.doc_id,
            text=document.text,
            metadata=metadata,
        )
        if wanted is not None and len(documents) >= len(wanted):
            break
    return documents


@dataclass(slots=True)
class OracleTopic:
    topic_id: str
    title: str
    narrative: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OracleRunEntry:
    qid: str
    doc_id: str
    rank: int
    score: float | None
    tag: str
    line_number: int


def _oracle_topic_from_row(row: Mapping[str, object]) -> OracleTopic:
    topic_id = _clean_identifier(
        row.get("topic_id") or row.get("qid") or row.get("id")
    )
    if not topic_id:
        raise ValueError(f"OracleTopic row is missing topic_id/qid/id: {row}")
    title = _clean_identifier(
        row.get("title") or row.get("query") or row.get("topic") or topic_id
    )
    narrative = _clean_identifier(
        row.get("narrative") or row.get("description") or ""
    )
    metadata = {
        str(key): value
        for key, value in row.items()
        if key
        not in {
            "topic_id",
            "qid",
            "id",
            "title",
            "query",
            "topic",
            "narrative",
            "description",
        }
    }
    if "relevance_by_doc_id" not in metadata:
        relevance = _relevance_by_doc_id_from_row(row)
        if relevance:
            metadata["relevance_by_doc_id"] = relevance
    return OracleTopic(
        topic_id=topic_id,
        title=title,
        narrative=narrative,
        metadata=metadata,
    )


def load_oracle_topics(path: Path) -> dict[str, OracleTopic]:
    topics: dict[str, OracleTopic] = {}
    for row in _iter_tabular_records(path):
        topic = _oracle_topic_from_row(row)
        topics[topic.topic_id] = topic
    return topics


def load_oracle_runfile(
    path: Path,
    *,
    depth: int | None = None,
    qid_filter: Iterable[str] | None = None,
) -> list[OracleRunEntry]:
    allowed = (
        None
        if qid_filter is None
        else {_clean_identifier(qid) for qid in qid_filter}
    )
    rows: list[OracleRunEntry] = []
    per_topic_count: dict[str, int] = defaultdict(int)
    with _open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            lowered = [part.lower() for part in parts]
            if lowered[0] == "id":
                if len(lowered) >= 2 and lowered[1] in {
                    "page_id",
                    "pageid",
                    "page-id",
                }:
                    continue
                raise ValueError(
                    f"Unexpected Task 1 header at line {line_number}: {stripped!r}"
                )
            if len(parts) >= 6:
                qid, _, doc_id, rank, score, tag = parts[:6]
                parsed_rank = int(float(rank))
                parsed_score: float | None = _coerce_float(score)
            elif len(parts) == 2:
                qid, doc_id = parts
                parsed_rank = per_topic_count[qid] + 1
                parsed_score = None
                tag = path.stem
            else:
                raise ValueError(
                    f"Malformed Task 1 line {line_number} in {path}: {line.rstrip()}"
                )
            if allowed is not None and qid not in allowed:
                continue
            per_topic_count[qid] += 1
            if depth is not None and parsed_rank > depth:
                continue
            rows.append(
                OracleRunEntry(
                    qid=qid,
                    doc_id=doc_id,
                    rank=parsed_rank,
                    score=parsed_score,
                    tag=tag,
                    line_number=line_number,
                )
            )
    return rows


def oracle_normalize_distribution(values: Mapping[str, float] | None) -> dict[str, float]:
    if not values:
        return {}
    positive = {
        str(name): float(value)
        for name, value in values.items()
        if float(value) > 0.0
    }
    total = sum(positive.values())
    if total <= 0.0:
        return {}
    return {name: value / total for name, value in positive.items()}


def _oracle_mapping_vector(raw: object) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    return oracle_normalize_distribution(
        {str(key): float(value) for key, value in raw.items()}
    )


def _oracle_doc_id_from_row(row: Mapping[str, object]) -> str:
    doc_id = _clean_identifier(
        row.get("doc_id") or row.get("id") or row.get("page_id")
    )
    if not doc_id:
        raise ValueError(f"Label row is missing doc_id/id/page_id: {row}")
    return doc_id


def load_oracle_label_vectors(
    path: Path,
    *,
    doc_ids: Iterable[str] | None = None,
) -> dict[str, dict[str, object]]:
    wanted = (
        None
        if doc_ids is None
        else {_clean_identifier(doc_id) for doc_id in doc_ids}
    )
    labels: dict[str, dict[str, object]] = {}
    for row in _iter_tabular_records(path):
        doc_id = _oracle_doc_id_from_row(row)
        if wanted is not None and doc_id not in wanted:
            continue
        page_geo = _oracle_mapping_vector(
            row.get("group_vector_page_geo") or row.get("page_geo")
        )
        gender = _oracle_mapping_vector(
            row.get("group_vector_gender")
            or row.get("gender_vector")
            or row.get("gender")
        )
        if not page_geo:
            page_geo = _binary_region_vector(row.get("page_subcont_regions"))
        if not gender and isinstance(row.get("gender"), list):
            gender = _binary_gender_vector(row["gender"])
        labels[doc_id] = {
            "group_vector_page_geo": page_geo,
            "group_vector_gender": gender,
        }
    return labels
