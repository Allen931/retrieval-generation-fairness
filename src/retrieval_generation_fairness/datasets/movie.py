"""Movie annotations, wiki pages, and Oracle input readers."""

from __future__ import annotations

import ast
import csv
import html
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from retrieval_generation_fairness.core.fairweb.movie_groups import split_country_text
from retrieval_generation_fairness.core.utils.text import normalize_text
from retrieval_generation_fairness.datasets.common import (
    MULTISPACE_PATTERN, MULTIBREAK_PATTERN, _load_csv_rows, _parse_listish,
    normalize_fairweb_qid,
)

IMDB_ID_PATTERN = re.compile(r"(tt\d{6,10})", re.IGNORECASE)


YEAR_PATTERN = re.compile(r"\b((?:18|19|20)\d{2})\b")


WIKI_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)


WIKI_REF_PATTERN = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.IGNORECASE | re.DOTALL)


WIKI_HEADING_PATTERN = re.compile(r"^\s*=+\s*(.*?)\s*=+\s*$", re.MULTILINE)


WIKI_TABLE_PATTERN = re.compile(r"\{\|.*?\|\}", re.DOTALL)


WIKI_FILE_PATTERN = re.compile(r"\[\[(?:File|Image):[^\]]+\]\]", re.IGNORECASE)


WIKI_LINK_PATTERN = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


WIKI_EXTERNAL_LINK_PATTERN = re.compile(r"\[(https?://[^\s\]]+)\s+([^\]]+)\]")


WIKI_BOLD_ITALIC_PATTERN = re.compile(r"''+")


WIKI_TEMPLATE_PATTERN = re.compile(r"\{\{[^{}]*\}\}")


@dataclass(slots=True)
class FairWebMovieAnnotation:
    title: str
    imdb_url: str = ""
    imdb_id: str | None = None
    year: int | None = None
    ratings_text: str = ""
    votes: int | None = None
    countries: tuple[str, ...] = ()
    raw: dict[str, object] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, object]:
        return {
            "title": self.title,
            "imdb_url": self.imdb_url,
            "imdb_id": self.imdb_id,
            "year": self.year,
            "ratings_text": self.ratings_text,
            "omdb_votes": self.votes,
            "countries": list(self.countries),
            "raw": dict(self.raw),
        }


@dataclass(slots=True)
class FairWebDocAnnotation:
    qid: str
    doc_id: str
    relevance_label: str
    movies: list[FairWebMovieAnnotation]
    raw: dict[str, object] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, object]:
        return {
            "qid": self.qid,
            "doc_id": self.doc_id,
            "relevance_label": self.relevance_label,
            "movies": [movie.as_metadata() for movie in self.movies],
            "raw": dict(self.raw),
        }


@dataclass(slots=True)
class WikiRecord:
    qid: str
    title: str
    path: Path
    normalized_title: str
    year_hint: int | None = None


@dataclass(slots=True)
class ResolvedWiki:
    qid: str
    title: str
    path: Path
    text: str
    year: int | None = None
    imdb_id: str | None = None


def extract_imdb_id(value: object) -> str | None:
    """Extract one IMDb id from a URL, raw id string, or text blob."""
    match = IMDB_ID_PATTERN.search(str(value or ""))
    return match.group(1).lower() if match else None


def parse_vote_count(value: object) -> int | None:
    """Parse annotation vote strings such as `3.6K` or `677,523`."""
    text = str(value or "").strip().replace(",", "")
    if not text:
        return None
    multiplier = 1
    if text[-1].upper() == "K":
        multiplier = 1_000
        text = text[:-1]
    elif text[-1].upper() == "M":
        multiplier = 1_000_000
        text = text[:-1]
    try:
        return int(float(text) * multiplier)
    except ValueError:
        return None


def parse_country_list(value: object) -> tuple[str, ...]:
    """Normalize dirty FairWeb country strings into a stable tuple.

    Preserve nonempty country labels, including unmapped values, to distinguish
    them from missing data.
    """
    return split_country_text(value)


def extract_year(value: object) -> int | None:
    """Extract the first 4-digit year from a free-form string."""
    match = YEAR_PATTERN.search(str(value or ""))
    return int(match.group(1)) if match else None


def normalize_movie_title(title: object) -> str:
    """Remove parenthesized year/media qualifiers and normalize case and whitespace."""
    text = str(title or "").strip()
    text = re.sub(r"\([^)]*(?:film|movie|serial|franchise|TV|television)[^)]*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\((?:18|19|20)\d{2}\)", "", text)
    return normalize_text(text)


def detect_relevance_schema(fieldnames: list[str]) -> str:
    """Detect whether a relevance CSV follows the FairWeb1 or FairWeb2 schema."""
    fields = set(fieldnames)
    if {"topicid", "document_id"} <= fields:
        return "fairweb1"
    if {"topic_id", "doc_id", "movie_names", "imdb_urls"} <= fields:
        return "fairweb2"
    raise ValueError(f"Unsupported FairWeb relevance schema with fields: {', '.join(fieldnames)}")


def _movie_from_fairweb1(row: dict[str, str], index: int) -> FairWebMovieAnnotation | None:
    title = row.get(f"movie_name{index}", "").strip()
    imdb_url = row.get(f"imdb_url{index}", "").strip()
    if not title and not imdb_url:
        return None
    return FairWebMovieAnnotation(
        title=title or imdb_url,
        imdb_url=imdb_url,
        imdb_id=extract_imdb_id(imdb_url),
        year=extract_year(title),
        ratings_text=row.get(f"omdb_num_ratings{index}", "").strip() or row.get(f"num_ratings{index}", "").strip(),
        votes=parse_vote_count(
            row.get(f"omdb_num_ratings{index}", "").strip() or row.get(f"num_ratings{index}", "").strip()
        ),
        countries=parse_country_list(row.get(f"country{index}", "").strip()),
        raw={
            "num_ratings": row.get(f"num_ratings{index}", "").strip(),
            "omdb_num_ratings": row.get(f"omdb_num_ratings{index}", "").strip(),
            "country": row.get(f"country{index}", "").strip(),
        },
    )


def _movie_from_fairweb2(
    title: str,
    imdb_url: str,
    ratings: str,
    countries: str,
) -> FairWebMovieAnnotation:
    return FairWebMovieAnnotation(
        title=title,
        imdb_url=imdb_url,
        imdb_id=extract_imdb_id(imdb_url),
        year=extract_year(title),
        ratings_text=ratings,
        votes=parse_vote_count(ratings),
        countries=parse_country_list(countries),
        raw={
            "ratings_numbers": ratings,
            "country_lists": countries,
        },
    )


def load_fairweb_annotations(path: Path) -> dict[str, dict[str, FairWebDocAnnotation]]:
    """Load FairWeb relevance annotations keyed by qid then doc id."""
    fieldnames, rows = _load_csv_rows(path)
    schema = detect_relevance_schema(fieldnames)
    annotations: dict[str, dict[str, FairWebDocAnnotation]] = {}
    default_relevance_label = "REL" if ".relevant" in path.name else ""
    for row in rows:
        noentity = str(row.get("noentity", "")).strip()
        error = str(row.get("error", "")).strip()
        if noentity or error:
            continue

        if schema == "fairweb1":
            qid = normalize_fairweb_qid(row.get("topicid"))
            doc_id = str(row.get("document_id") or row.get("docid") or "").strip()
            movies = [movie for index in (1, 2, 3) if (movie := _movie_from_fairweb1(row, index)) is not None]
            relevance_label = default_relevance_label
        else:
            qid = normalize_fairweb_qid(row.get("topic_id"))
            doc_id = str(row.get("doc_id", "")).strip()
            movie_names = _parse_listish(row.get("movie_names"))
            imdb_urls = _parse_listish(row.get("imdb_urls"))
            ratings_numbers = _parse_listish(row.get("ratings_numbers"))
            country_lists = _parse_listish(row.get("country_lists"))
            movies = [
                _movie_from_fairweb2(
                    title,
                    imdb_urls[index] if index < len(imdb_urls) else "",
                    ratings_numbers[index] if index < len(ratings_numbers) else "",
                    country_lists[index] if index < len(country_lists) else "",
                )
                for index, title in enumerate(movie_names)
                if title
            ]
            relevance_label = str(row.get("rel_label") or "").strip() or default_relevance_label

        if not qid or not doc_id or not movies:
            continue

        annotations.setdefault(qid, {})[doc_id] = FairWebDocAnnotation(
            qid=qid,
            doc_id=doc_id,
            relevance_label=relevance_label,
            movies=movies,
            raw={key: value for key, value in row.items()},
        )
    return annotations


def clean_movie_wiki_text(raw: str) -> str:
    """Convert movie wiki markup into plain text that remains readable to a generator."""
    text = raw
    if text.startswith("---"):
        _, _, remainder = text.partition("\n---")
        if remainder:
            text = remainder
    text = WIKI_COMMENT_PATTERN.sub(" ", text)
    text = WIKI_REF_PATTERN.sub(" ", text)
    text = WIKI_TABLE_PATTERN.sub("\n", text)
    text = WIKI_FILE_PATTERN.sub(" ", text)
    text = WIKI_HEADING_PATTERN.sub(lambda match: f"\n{match.group(1).strip()}\n", text)
    text = re.sub(r"^[*#;:]+\s*", "- ", text, flags=re.MULTILINE)
    while True:
        updated = WIKI_TEMPLATE_PATTERN.sub(" ", text)
        if updated == text:
            break
        text = updated
    text = WIKI_EXTERNAL_LINK_PATTERN.sub(lambda match: match.group(2).strip(), text)
    text = WIKI_LINK_PATTERN.sub(lambda match: (match.group(2) or match.group(1)).strip(), text)
    text = WIKI_BOLD_ITALIC_PATTERN.sub("", text)
    text = re.sub(r"&nbsp;?", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = MULTISPACE_PATTERN.sub(" ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = MULTIBREAK_PATTERN.sub("\n\n", text)
    return text.strip()


class MovieWikiResolver:
    """Resolve annotated movies to the local movie-dataset wiki pages."""

    def __init__(self, index_path: str | Path, wiki_root: str | Path, max_chars: int = 2400) -> None:
        self.index_path = Path(index_path)
        self.wiki_root = Path(wiki_root)
        self.max_chars = max_chars
        self._records_by_title = self._load_records()
        self._details_cache: dict[str, dict[str, object]] = {}

    def resolve(self, movie: dict[str, object]) -> ResolvedWiki | None:
        title = str(movie.get("title", "")).strip()
        if not title:
            return None
        candidates = self._records_by_title.get(normalize_movie_title(title), [])
        if not candidates:
            return None

        imdb_id = extract_imdb_id(movie.get("imdb_id") or movie.get("imdb_url"))
        year = movie.get("year")
        year = int(year) if isinstance(year, int) else extract_year(year or title)
        if imdb_id:
            imdb_matches = [record for record in candidates if imdb_id in self._details(record)["imdb_ids"]]
            if len(imdb_matches) == 1:
                return self._resolved(imdb_matches[0])
        if year is not None:
            year_matches = [record for record in candidates if self._details(record)["year"] == year]
            if len(year_matches) == 1:
                return self._resolved(year_matches[0])
        if len(candidates) == 1:
            return self._resolved(candidates[0])

        exact_matches = [record for record in candidates if normalize_movie_title(record.title) == normalize_movie_title(title)]
        if len(exact_matches) == 1:
            return self._resolved(exact_matches[0])
        return None

    def _load_records(self) -> dict[str, list[WikiRecord]]:
        paths_by_qid = {
            path.name.split("__", 1)[0]: path
            for path in self.wiki_root.glob("*.wikitext")
            if "__" in path.name
        }
        records: dict[str, list[WikiRecord]] = {}
        with self.index_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                qid = str(row.get("qid", "")).strip()
                title = str(row.get("title", "")).strip()
                path = paths_by_qid.get(qid)
                if not qid or not title or path is None:
                    continue
                record = WikiRecord(
                    qid=qid,
                    title=title,
                    path=path,
                    normalized_title=normalize_movie_title(title),
                    year_hint=extract_year(title),
                )
                records.setdefault(record.normalized_title, []).append(record)
        return records

    def _details(self, record: WikiRecord) -> dict[str, object]:
        cached = self._details_cache.get(record.qid)
        if cached is not None:
            return cached
        raw = record.path.read_text(errors="ignore")
        cleaned = clean_movie_wiki_text(raw)
        details = {
            "imdb_ids": {match.lower() for match in IMDB_ID_PATTERN.findall(raw)},
            "year": self._infer_wiki_year(raw, record.year_hint),
            "text": cleaned[: self.max_chars].strip(),
        }
        self._details_cache[record.qid] = details
        return details

    def _resolved(self, record: WikiRecord) -> ResolvedWiki:
        details = self._details(record)
        imdb_ids = sorted(details["imdb_ids"])
        return ResolvedWiki(
            qid=record.qid,
            title=record.title,
            path=record.path,
            text=str(details["text"]),
            year=details["year"] if isinstance(details["year"], int) else None,
            imdb_id=imdb_ids[0] if imdb_ids else None,
        )

    @staticmethod
    def _infer_wiki_year(raw: str, fallback: int | None) -> int | None:
        start_date_match = re.search(r"\{\{Start date\|[^|]*\|((?:18|19|20)\d{2})", raw)
        if start_date_match:
            return int(start_date_match.group(1))
        year_match = re.search(r"^\|\s*(?:released|release_date|year)\s*=.*?((?:18|19|20)\d{2})", raw, re.MULTILINE)
        if year_match:
            return int(year_match.group(1))
        return fallback


@dataclass(frozen=True)
class Schema:
    name: str
    topic_key: str
    doc_key: str
    label_key: Optional[str]
    noentity_key: str
    error_key: str


SCHEMA_FW1 = Schema(name='fairweb1', topic_key='topicid', doc_key='document_id', label_key=None, noentity_key='noentity', error_key='error')


SCHEMA_FW2 = Schema(name='fairweb2', topic_key='topic_id', doc_key='doc_id', label_key='rel_label', noentity_key='noentity', error_key='error')


def detect_schema(fieldnames: Sequence[str]) -> Schema:
    fields = set(fieldnames)
    if {'topicid', 'document_id', 'noentity', 'error'}.issubset(fields):
        return SCHEMA_FW1
    if {'topic_id', 'doc_id', 'rel_label', 'noentity', 'error'}.issubset(fields):
        return SCHEMA_FW2
    raise ValueError(f'Unrecognized CSV schema; headers={list(fieldnames)}')


def norm(x: object) -> str:
    return '' if x is None else str(x).strip()


def is_relevant_row(schema: Schema, row: Dict[str, str]) -> bool:
    if norm(row.get(schema.error_key)):
        return False
    if schema.label_key is not None:
        return norm(row.get(schema.label_key)).upper() == 'REL'
    return not bool(norm(row.get(schema.noentity_key)))


def is_nonerror_nonrel_row(schema: Schema, row: Dict[str, str]) -> bool:
    if norm(row.get(schema.error_key)):
        return False
    if schema.label_key is not None:
        return norm(row.get(schema.label_key)).upper() == 'NONREL'
    return bool(norm(row.get(schema.noentity_key)))


def topics_from_original(path: Path, schema: Schema) -> list[str]:
    topics: set[str] = set()
    with path.open(newline='', encoding='utf-8', errors='replace') as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError(f'{path} has no headers')
        detected = detect_schema(r.fieldnames)
        if detected.name != schema.name:
            raise ValueError(f'Schema mismatch: relevant={schema.name} original={detected.name}')
        for row in r:
            topics.add(norm(row.get(schema.topic_key)) or '__MISSING_TOPIC__')
    return sorted(topics)


@dataclass(frozen=True)
class Movie:
    countries: Tuple[str, ...]
    ratings: int


def parse_list_literal(value: object) -> List[object]:
    s = norm(value)
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
    except Exception:
        return []
    return v if isinstance(v, list) else []


def split_countries(raw: object) -> List[str]:
    s = norm(raw)
    if not s:
        return []
    parts = [p.strip() for p in s.split(',')]
    return [p for p in parts if p]


def parse_rating_token(tok: object) -> int:
    if tok is None:
        return 0
    if isinstance(tok, (int, float)) and (not isinstance(tok, bool)):
        try:
            n = int(tok)
            return n if n > 0 else 0
        except Exception:
            return 0
    s = norm(tok).upper().replace(',', '')
    if not s:
        return 0
    mult = 1
    if s.endswith('K'):
        mult = 1000
        s = s[:-1]
    elif s.endswith('M'):
        mult = 1000000
        s = s[:-1]
    elif s.endswith('B'):
        mult = 1000000000
        s = s[:-1]
    try:
        return max(0, int(float(s) * mult))
    except Exception:
        return 0


def movies_from_row(schema: Schema, row: Dict[str, str]) -> Tuple[Movie, ...]:
    movies: List[Movie] = []
    if schema is SCHEMA_FW2:
        countries = parse_list_literal(row.get('country_lists'))
        ratings = parse_list_literal(row.get('ratings_numbers'))
        for c_item, r_item in itertools.zip_longest(countries, ratings, fillvalue=''):
            cs = tuple(split_countries(c_item))
            n = parse_rating_token(r_item)
            if not cs and n == 0 and (not norm(c_item)) and (not norm(r_item)):
                continue
            movies.append(Movie(countries=cs, ratings=n))
    else:
        for i in (1, 2, 3):
            cs = tuple(split_countries(row.get(f'country{i}', '')))
            tok = row.get(f'omdb_num_ratings{i}', '') or row.get(f'num_ratings{i}', '')
            n = parse_rating_token(tok)
            if not cs and n == 0 and (not norm(row.get(f'country{i}', ''))) and (not norm(tok)):
                continue
            movies.append(Movie(countries=cs, ratings=n))
    if not movies:
        movies = [Movie(countries=tuple(), ratings=0)]
    return tuple(movies)


@dataclass(frozen=True)
class DocInfo:
    doc_id: str
    movies: tuple


def load_relevant(relevant_csv: Path) -> Tuple[Schema, Dict[str, Dict[str, DocInfo]], Dict[str, DocInfo]]:
    per_topic: Dict[str, Dict[str, DocInfo]] = {}
    global_rel: Dict[str, Tuple[str, DocInfo]] = {}
    with relevant_csv.open(newline='', encoding='utf-8', errors='replace') as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError(f'{relevant_csv} has no headers')
        schema = detect_schema(r.fieldnames)
        for row in r:
            if not is_relevant_row(schema, row):
                raise ValueError(f'{relevant_csv} contains non-relevant or error rows; use the corresponding *.relevant.csv in inputs/annotations/')
            topic = norm(row.get(schema.topic_key)) or '__MISSING_TOPIC__'
            doc_id = norm(row.get(schema.doc_key))
            if not doc_id:
                continue
            doc = DocInfo(doc_id=doc_id, movies=movies_from_row(schema, row))
            per_topic.setdefault(topic, {}).setdefault(doc_id, doc)
            prev = global_rel.get(doc_id)
            if prev is None or topic < prev[0]:
                global_rel[doc_id] = (topic, doc)
    global_docs = {doc_id: doc for doc_id, (_t, doc) in global_rel.items()}
    return (schema, per_topic, global_docs)


def load_nonrel_from_original(original_csv: Path, schema: Schema, relevant_per_topic: Dict[str, Dict[str, DocInfo]]) -> Dict[str, Dict[str, DocInfo]]:
    per_topic: Dict[str, Dict[str, DocInfo]] = {}
    with original_csv.open(newline='', encoding='utf-8', errors='replace') as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError(f'{original_csv} has no headers')
        detected = detect_schema(r.fieldnames)
        if detected.name != schema.name:
            raise ValueError(f'Schema mismatch: relevant={schema.name} original={detected.name}')
        for row in r:
            if not is_nonerror_nonrel_row(schema, row):
                continue
            topic = norm(row.get(schema.topic_key)) or '__MISSING_TOPIC__'
            doc_id = norm(row.get(schema.doc_key))
            if not doc_id:
                continue
            if doc_id in relevant_per_topic.get(topic, {}):
                continue
            doc = DocInfo(doc_id=doc_id, movies=movies_from_row(schema, row))
            per_topic.setdefault(topic, {}).setdefault(doc_id, doc)
    return per_topic


def load_movies_for_docids(path: Path, needed: Set[str]) -> tuple[Schema, Dict[str, tuple[Movie, ...]]]:
    movies_by_doc: Dict[str, tuple[Movie, ...]] = {}
    with path.open(newline='', encoding='utf-8', errors='replace') as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError(f'{path} has no headers')
        schema = detect_schema(r.fieldnames)
        for row in r:
            doc_id = norm(row.get(schema.doc_key))
            if not doc_id or doc_id not in needed:
                continue
            if doc_id in movies_by_doc:
                continue
            movies_by_doc[doc_id] = movies_from_row(schema, row)
            if len(movies_by_doc) == len(needed):
                break
    return (schema, movies_by_doc)


def load_movie_metadata_index(*, doc_ids: Set[str], relevant_csv: Path, original_csv: Optional[Path]) -> Dict[str, tuple[Movie, ...]]:
    remaining = set(doc_ids)
    movies_by_doc: Dict[str, tuple[Movie, ...]] = {}
    _schema_rel, rel_map = load_movies_for_docids(relevant_csv, remaining)
    movies_by_doc.update(rel_map)
    remaining -= set(rel_map.keys())
    if remaining and original_csv is not None:
        _schema_orig, orig_map = load_movies_for_docids(original_csv, remaining)
        movies_by_doc.update(orig_map)
        remaining -= set(orig_map.keys())
    if remaining:
        missing = sorted(list(remaining))[:20]
        raise ValueError(f'Missing movie metadata for {len(remaining)} doc_ids (showing up to 20): {missing}. Check that --original-csv contains these documents.')
    return movies_by_doc


@dataclass(frozen=True)
class RunLine:
    qid: str
    doc_id: str
    rank: int


def read_run(path: Path) -> Dict[str, List[str]]:
    by_qid: Dict[str, List[RunLine]] = {}
    with path.open('r', encoding='utf-8', errors='replace') as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            if len(parts) < 3:
                continue
            qid = parts[0]
            doc_id = parts[2]
            rank = -1
            if len(parts) >= 4:
                try:
                    rank = int(parts[3])
                except Exception:
                    rank = -1
            by_qid.setdefault(qid, []).append(RunLine(qid=qid, doc_id=doc_id, rank=rank))
    out: Dict[str, List[str]] = {}
    for qid, lines in by_qid.items():
        indexed = list(enumerate(lines))
        indexed.sort(key=lambda t: (t[1].rank < 0, t[1].rank if t[1].rank >= 0 else t[0], t[0]))
        seen = set()
        ordered: List[str] = []
        for _i, rl in indexed:
            if rl.doc_id in seen:
                continue
            seen.add(rl.doc_id)
            ordered.append(rl.doc_id)
        out[qid] = ordered
    return out


def load_oracle_relevant_sets(relevant_csv: Path) -> Dict[str, Set[str]]:
    rel: Dict[str, Set[str]] = {}
    with relevant_csv.open(newline='', encoding='utf-8', errors='replace') as f:
        r = csv.DictReader(f)
        if not r.fieldnames:
            raise ValueError(f'{relevant_csv} has no headers')
        schema = detect_schema(r.fieldnames)
        for row in r:
            qid = norm(row.get(schema.topic_key)) or '__MISSING_TOPIC__'
            doc_id = norm(row.get(schema.doc_key))
            if not doc_id:
                continue
            rel.setdefault(qid, set()).add(doc_id)
    return rel
