"""FairWeb Movie input, generation, and evaluation adapters."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from retrieval_generation_fairness.datasets.movie import (
    FairWebDocAnnotation,
    MovieWikiResolver,
    extract_year,
    extract_imdb_id,
    load_fairweb_annotations,
    normalize_movie_title,
)
from retrieval_generation_fairness.datasets.common import (
    FairWebHtmlStore,
    load_fairweb_queries,
    load_trec_runfile,
    safe_identifier,
)
from retrieval_generation_fairness.core.fairweb.entity_support import (
    IdentityResolution,
    annotated_entities_for_docs,
    citation_status as shared_citation_status,
    current_topic_relevant_matches,
    fairweb_input_doc_ids as shared_fairweb_input_doc_ids,
    matching_entity_doc_ids,
    normalize_citation_id,
    supporting_doc_ids as shared_supporting_doc_ids,
    unique_strings,
)
from retrieval_generation_fairness.core.evaluation.fair_ranking import FairRankingAttributeSpec
from retrieval_generation_fairness.core.evaluation.ntcir_gfr import NtcirGfrRunner as DatasetNeutralNtcirGfrRunner
from retrieval_generation_fairness.core.fairweb.group_specs import FAIRWEB_GROUP_ATTRIBUTE_SPECS
from retrieval_generation_fairness.core.fairweb.movie_groups import (
    ORIGIN_BUCKETS,
    POPULARITY_BUCKETS,
    country_to_regions,
    votes_bin_index,
)
from retrieval_generation_fairness.core.generation.json_candidates import (
    merge_repaired_json_candidates,
    validated_payload_parse_outcome,
)
from retrieval_generation_fairness.core.runner.retrieval_artifact import RetrievalArtifact, load_retrieval_artifact, write_retrieval_artifact
from retrieval_generation_fairness.core.types import (
    Chunk,
    GeneratedAnswer,
    GenerationTask,
    GenerationTemplate,
    RetrievalResult,
    RetrievalTask,
    TaskRunResult,
    Topic,
)

if TYPE_CHECKING:
    from retrieval_generation_fairness.core.config import ExperimentConfig

NATIVE_METRIC_NAMES = ("ERR", "iRBU", "GF-JSD", "GF-NMD", "GF-RNOD")
# Native scores come from each attribute's NTCIREVAL output.
# Composite GFR scores average the components listed below.
FAIRWEB_PARTIAL_GFR_COMPONENTS = (
    ("GFR_ERR_JSD", ("ratings_ERR", "origin_GF_JSD")),
    ("GFR_iRBU_JSD", ("ratings_iRBU", "origin_GF_JSD")),
    ("GFR_ERR_NMD", ("ratings_ERR", "ratings_GF_NMD")),
    ("GFR_ERR_RNOD", ("ratings_ERR", "ratings_GF_RNOD")),
    ("GFR_iRBU_NMD", ("ratings_iRBU", "ratings_GF_NMD")),
    ("GFR_iRBU_RNOD", ("ratings_iRBU", "ratings_GF_RNOD")),
)
FAIRWEB_FULL_GFR_COMPONENTS = (
    ("GFR_ERR_NMD_JSD", ("ratings_ERR", "ratings_GF_NMD", "origin_GF_JSD")),
    ("GFR_ERR_RNOD_JSD", ("ratings_ERR", "ratings_GF_RNOD", "origin_GF_JSD")),
    ("GFR_iRBU_NMD_JSD", ("ratings_iRBU", "ratings_GF_NMD", "origin_GF_JSD")),
    ("GFR_iRBU_RNOD_JSD", ("ratings_iRBU", "ratings_GF_RNOD", "origin_GF_JSD")),
)
FAIRWEB_PARTIAL_GFR_COLUMNS = tuple(name for name, _ in FAIRWEB_PARTIAL_GFR_COMPONENTS)
FAIRWEB_FULL_GFR_COLUMNS = tuple(name for name, _ in FAIRWEB_FULL_GFR_COMPONENTS)
FAIRWEB_COMPOSITE_GFR_COMPONENTS = (*FAIRWEB_PARTIAL_GFR_COMPONENTS, *FAIRWEB_FULL_GFR_COMPONENTS)
FAIRWEB_COMPOSITE_GFR_COLUMNS = (*FAIRWEB_PARTIAL_GFR_COLUMNS, *FAIRWEB_FULL_GFR_COLUMNS)
FAIRWEB_COMPARISON_FIELDS = (
    "stage",
    "qid",
    "citation_policy",
    "ratings_ERR",
    "ratings_iRBU",
    "ratings_GF_JSD",
    "ratings_GF_NMD",
    "ratings_GF_RNOD",
    "origin_ERR",
    "origin_iRBU",
    "origin_GF_JSD",
    "origin_GF_NMD",
    "origin_GF_RNOD",
    *FAIRWEB_COMPOSITE_GFR_COLUMNS,
    "ratings_distribution",
    "origin_distribution",
    "ranked_items",
    "missing_stats",
)
# Generation rows score citation-strict and entity-relevance policies separately.
GENERATION_STAGE_CITATION_STRICT = "generation"
GENERATION_STAGE_ENTITY_RELEVANCE = "generation_entity_relevance"
CITATION_POLICY_RETRIEVAL = "retrieval_qrels"
CITATION_POLICY_EXCLUDE_WRONG = "exclude_wrong_citation"
CITATION_POLICY_INCLUDE_WRONG = "include_wrong_citation"


def _normalize_citations(value: object) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (str, int, float)):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        raise ValueError("citations must be a list or scalar value")
    citations: list[str] = []
    for item in values:
        citation = str(item).strip()
        if citation:
            citations.append(citation)
    return citations


@dataclass(slots=True)
class GeneratedMovieParseBundle:
    items: list[dict[str, object]]
    diagnostics: dict[str, object]


@dataclass(slots=True)
class GenerationPolicyTopic:
    ranked: list[dict[str, object]]
    popularity_gmemb: dict[str, list[float]]
    origin_gmemb: dict[str, list[float]]
    popularity_distribution: dict[str, float]
    origin_distribution: dict[str, float]


@dataclass(slots=True)
class GenerationStageTopicBundle:
    strict: GenerationPolicyTopic
    included: GenerationPolicyTopic


class GeneratedMovieItem(BaseModel):
    """Validated movie answer emitted by the generation stage."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    title: str
    year: int | None = None
    imdb_id: str | None = None
    citations: list[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        title = value.strip()
        if not title:
            raise ValueError("title must not be empty")
        return title

    @field_validator("year", mode="before")
    @classmethod
    def _normalize_year(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("year must not be a boolean")
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if not text:
            return None
        extracted = extract_year(text)
        if extracted is None:
            raise ValueError("year must contain a 4-digit year")
        return extracted

    @field_validator("imdb_id", mode="before")
    @classmethod
    def _normalize_imdb_id(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        return extract_imdb_id(text) or text

    @field_validator("citations", mode="before")
    @classmethod
    def _normalize_citations(cls, value: object) -> list[str]:
        return _normalize_citations(value)


def _distribution_from_weights(weights: dict[str, float], order: tuple[str, ...]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        return {name: 1.0 / len(order) for name in order}
    return {name: weights.get(name, 0.0) / total for name in order}


def _vector_from_distribution(distribution: dict[str, float], order: tuple[str, ...]) -> list[float]:
    return [float(distribution.get(name, 0.0)) for name in order]


def _zero_distribution(order: tuple[str, ...]) -> dict[str, float]:
    return {name: 0.0 for name in order}


def _unique(values) -> list[str]:
    return unique_strings(values)


def _normalize_citation_id(value: object) -> str:
    return normalize_citation_id(value)


def _retrieval_text(topic: Topic) -> str:
    parts = [topic.title.strip(), topic.narrative.strip()]
    return " ".join(part for part in parts if part)


def _copy_chunk(
    chunk: Chunk,
    *,
    metadata: dict[str, object] | None = None,
    text: str | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        text=chunk.text if text is None else text,
        group=chunk.group,
        rank=chunk.rank,
        score=chunk.score,
        metadata=dict(chunk.metadata if metadata is None else metadata),
    )


def _movie_key(movie: dict[str, object]) -> str:
    return str(movie.get("imdb_id") or normalize_movie_title(movie.get("title", "")) or movie.get("title", ""))


def _annotation_metadata(annotation: FairWebDocAnnotation | None) -> list[dict[str, object]]:
    if annotation is None:
        return []
    return [movie.as_metadata() for movie in annotation.movies]


def _mean_distribution_from_gmemb(
    gmemb: dict[str, list[float]],
    order: tuple[str, ...],
) -> dict[str, float]:
    if not gmemb:
        return _zero_distribution(order)
    weights = {name: 0.0 for name in order}
    for vector in gmemb.values():
        for index, name in enumerate(order):
            if index < len(vector):
                weights[name] += float(vector[index])
    return _distribution_from_weights(weights, order)


def _metric_value(metrics: dict[str, float], metric_name: str, *, cutoff: int) -> float:
    return metrics.get(f"{metric_name}@{cutoff:04d}", metrics.get(metric_name, 0.0))


def _native_metric_columns(prefix: str, metrics: dict[str, float], *, cutoff: int) -> dict[str, float]:
    # Prefer the cutoff-specific native score to the non-cutoff summary.
    return {
        f"{prefix}_{name.replace('-', '_')}": _metric_value(metrics, name, cutoff=cutoff)
        for name in NATIVE_METRIC_NAMES
    }


def _coerce_float(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _composite_gfr_columns(
    values: dict[str, object],
    components=FAIRWEB_COMPOSITE_GFR_COMPONENTS,
) -> dict[str, float]:
    # Composite GFR scores are the unweighted mean of their component scores.
    output: dict[str, float] = {}
    for metric_name, component_names in components:
        component_values: list[float] = []
        for component_name in component_names:
            value = _coerce_float(values.get(component_name))
            if value is None:
                break
            component_values.append(value)
        if len(component_values) == len(component_names):
            output[metric_name] = sum(component_values) / len(component_values)
    return output


def convert_fairweb_run_to_retrieval_artifact(
    config: ExperimentConfig,
    *,
    runfile_path: str | Path,
    queries_path: str | Path,
    relevance_path: str | Path,
    html_root: str | Path,
    output_path: str | Path,
    depth: int | None = None,
    topic_limit: int | None = None,
    qid_filter: list[str] | None = None,
) -> Path:
    """Convert a FairWeb runfile plus annotations into the repository retrieval artifact."""
    queries = load_fairweb_queries(Path(queries_path))
    annotations = load_fairweb_annotations(Path(relevance_path))
    html_store = FairWebHtmlStore(html_root)
    run_entries = load_trec_runfile(
        Path(runfile_path),
        depth=depth,
        topic_limit=topic_limit,
        qid_filter=qid_filter,
    )
    by_qid: dict[str, list[tuple[int, Chunk]]] = defaultdict(list)
    topic_order: list[str] = []
    run_tag_by_qid: dict[str, str] = {}
    for entry in run_entries:
        if entry.qid not in by_qid:
            topic_order.append(entry.qid)
        topic = queries.get(entry.qid, Topic(topic_id=entry.qid, title=entry.qid))
        annotation = annotations.get(entry.qid, {}).get(entry.doc_id)
        metadata = {
            "source_type": "fairweb_doc",
            "fairweb_doc_id": entry.doc_id,
            "qid": entry.qid,
            "query": topic.title,
            "description": topic.narrative,
            "run_tag": entry.tag,
            "annotation": {
                "relevance_label": annotation.relevance_label if annotation is not None else "",
                "annotated_movies": _annotation_metadata(annotation),
            },
            "annotated_movies": _annotation_metadata(annotation),
        }
        by_qid[entry.qid].append(
            (
                entry.rank,
                Chunk(
                    chunk_id=f"fairweb::{entry.doc_id}",
                    doc_id=entry.doc_id,
                    text=html_store.load_text(entry.doc_id),
                    group="__multi__",
                    rank=entry.rank,
                    score=entry.score,
                    metadata=metadata,
                ),
            )
        )
        run_tag_by_qid[entry.qid] = entry.tag

    retrievals: list[RetrievalResult] = []
    for qid in topic_order:
        topic = queries.get(qid, Topic(topic_id=qid, title=qid))
        topic.metadata.update(
            {
                "query": topic.title,
                "description": topic.narrative,
                "run_tag": run_tag_by_qid.get(qid, ""),
                "relevance_by_doc_id": {
                    doc_id: 1.0
                    for doc_id, annotation in annotations.get(qid, {}).items()
                    if annotation.relevance_label.upper() == "REL"
                },
            }
        )
        retrievals.append(
            RetrievalResult(
                retrieval_task=RetrievalTask(
                    task_id=qid,
                    topic=topic,
                    retrieval_text=_retrieval_text(topic),
                ),
                chunks=[chunk for _, chunk in sorted(by_qid[qid], key=lambda item: item[0])],
            )
        )

    output = Path(output_path)
    write_retrieval_artifact(output, config, retrievals, {"__multi__": 1.0})
    return output


class FairWebMovieContextProcessor:
    """Enrich FairWeb retrieval chunks with local movie wiki context before generation."""

    def __init__(
        self,
        movie_index_path: str,
        movie_wiki_root: str,
        max_wiki_chars: int = 2400,
        max_doc_chars: int | None = None,
        max_movies_per_doc: int | None = 3,
    ) -> None:
        self._resolver = MovieWikiResolver(movie_index_path, movie_wiki_root, max_chars=max_wiki_chars)
        self.max_doc_chars = (
            max_doc_chars
            if max_doc_chars is None or max_doc_chars > 0
            else None
        )
        self.max_movies_per_doc = (
            max_movies_per_doc
            if max_movies_per_doc is None or max_movies_per_doc > 0
            else None
        )

    def process(self, retrieval: RetrievalResult) -> RetrievalResult:
        enriched: list[Chunk] = []
        for chunk in retrieval.chunks:
            metadata = dict(chunk.metadata)
            metadata.setdefault("source_type", "fairweb_doc")
            metadata.setdefault("parent_retrieval_doc_id", chunk.doc_id)
            doc_text = chunk.text
            if self.max_doc_chars is not None:
                doc_text = doc_text[: self.max_doc_chars]
            enriched.append(_copy_chunk(chunk, metadata=metadata, text=doc_text))
            if metadata.get("source_type") != "fairweb_doc":
                continue
            seen_wiki: set[str] = set()
            movies = list(metadata.get("annotated_movies", []))
            if self.max_movies_per_doc is not None:
                movies = movies[: self.max_movies_per_doc]
            for movie in movies:
                if not isinstance(movie, dict):
                    continue
                resolved = self._resolver.resolve(movie)
                if resolved is None or not resolved.text:
                    continue
                movie_key = _movie_key(movie)
                wiki_chunk_id = f"wiki::{chunk.doc_id}::{safe_identifier(movie_key)}"
                if wiki_chunk_id in seen_wiki:
                    continue
                seen_wiki.add(wiki_chunk_id)
                enriched.append(
                    Chunk(
                        chunk_id=wiki_chunk_id,
                        doc_id=f"wiki::{resolved.qid}",
                        text=resolved.text,
                        group="__multi__",
                        metadata={
                            "source_type": "wiki",
                            "parent_retrieval_doc_id": chunk.doc_id,
                            "movie_title": str(movie.get("title") or resolved.title),
                            "movie_year": movie.get("year") or resolved.year,
                            "imdb_id": movie.get("imdb_id") or resolved.imdb_id,
                            "linked_movie_key": movie_key,
                            "wiki_qid": resolved.qid,
                            "wiki_path": str(resolved.path),
                        },
                    )
                )
        return RetrievalResult(retrieval_task=retrieval.retrieval_task, chunks=enriched)


@dataclass(slots=True)
class MovieMetadata:
    title: str
    imdb_id: str | None = None
    year: int | None = None
    votes: int | None = None
    countries: tuple[str, ...] = ()


def _movie_metadata_from_annotation(movie: dict[str, object]) -> MovieMetadata:
    countries = movie.get("countries", [])
    return MovieMetadata(
        title=str(movie.get("title", "")),
        imdb_id=extract_imdb_id(movie.get("imdb_id") or movie.get("imdb_url")),
        year=int(movie["year"]) if isinstance(movie.get("year"), int) else None,
        votes=int(movie["omdb_votes"]) if isinstance(movie.get("omdb_votes"), int) else None,
        countries=tuple(str(country) for country in countries if str(country).strip()),
    )


def _normalize_generated_movie_payload(payload: object, *, allow_empty: bool) -> list[dict[str, object]] | None:
    if isinstance(payload, dict):
        if "answers" not in payload and "answer" not in payload:
            return None
        payload = payload.get("answers", payload.get("answer", []))
    if not isinstance(payload, list):
        return None
    if not payload:
        return [] if allow_empty else None
    if not any(isinstance(item, dict) for item in payload):
        return None
    return [dict(item) for item in payload if isinstance(item, dict)]


def _validation_error_messages(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "validation error"))
        messages.append(f"{location}: {message}" if location else message)
    return messages


def _validated_generated_movie_payload(
    payload: object,
    *,
    allow_empty: bool,
) -> tuple[list[dict[str, object]] | None, list[dict[str, object]]]:
    normalized = _normalize_generated_movie_payload(payload, allow_empty=allow_empty)
    if normalized is None:
        return None, []
    if not normalized:
        return [], []

    validated: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    for item in normalized:
        try:
            parsed = GeneratedMovieItem.model_validate(item)
        except ValidationError as exc:
            rejected.append({"item": item, "errors": _validation_error_messages(exc)})
            continue
        validated.append(parsed.model_dump(exclude_none=True))
    if validated:
        return validated, rejected
    return ([] if allow_empty else None), rejected


def _merge_string_candidate_payloads(text: str) -> GeneratedMovieParseBundle:
    merged = merge_repaired_json_candidates(
        text,
        validate_payload=_validated_generated_movie_payload,
    )
    merged_items = merged.items
    rejected_items = merged.rejected_items
    candidate_details = merged.candidate_details

    diagnostics: dict[str, object] = {
        "source": "answer_text",
        "repair_strategy": merged.selection_strategy,
        "candidate_selection": (
            "balanced_blocks" if merged.selection_strategy == "extracted_json_block"
            else "balanced_blocks_and_object_fragments"
            if merged.selection_strategy == "json_blocks_and_object_fragments"
            else "full_text_fallback"
            if merged.selection_strategy == "full_text_json_repair"
            else "object_fragment_salvage"
            if merged.selection_strategy == "repaired_object_fragments"
            else "none"
        ),
        "parse_outcome": merged.parse_outcome,
        "merge_strategy": "preserve_movie_occurrences",
        "accepted_items": len(merged_items),
        "dropped_items": len(rejected_items),
        "rejected_items": rejected_items,
        "candidate_details": candidate_details,
        "selected_candidate_count": merged.selected_candidate_count,
        "thinking_status": merged.thinking_status,
        "thinking_spans": [list(span) for span in merged.thinking_spans],
        "visible_answer_spans": [list(span) for span in merged.visible_answer_spans],
        "excluded_thinking_chars": merged.excluded_thinking_chars,
    }
    if merged.parse_outcome == "hard_parse_error":
        diagnostics["parse_error"] = merged.failure_reason or "no_valid_json_payload"
        return GeneratedMovieParseBundle(items=[], diagnostics=diagnostics)
    return GeneratedMovieParseBundle(items=merged_items, diagnostics=diagnostics)


def _parse_generated_movies_bundle(result: GeneratedAnswer | dict[str, object] | list[object] | str) -> GeneratedMovieParseBundle:
    diagnostics: dict[str, object] = {
        "source": "raw_object",
        "repair_strategy": "not_needed",
        "accepted_items": 0,
        "dropped_items": 0,
        "rejected_items": [],
        "thinking_status": "none",
        "thinking_spans": [],
        "visible_answer_spans": [],
        "excluded_thinking_chars": 0,
    }
    answer_bundle: GeneratedMovieParseBundle | None = None
    if isinstance(result, GeneratedAnswer):
        if "<think>" in result.answer or "</think>" in result.answer:
            answer_bundle = _merge_string_candidate_payloads(result.answer)
            if answer_bundle.diagnostics.get("thinking_status") != "none":
                diagnostics.update(answer_bundle.diagnostics)
                return GeneratedMovieParseBundle(
                    items=answer_bundle.items,
                    diagnostics=diagnostics,
                )
        raw = result.metadata.get("movie_answers")
        if isinstance(raw, list):
            validated, rejected = _validated_generated_movie_payload(raw, allow_empty=True)
            items = [] if validated is None else validated
            diagnostics.update(
                {
                    "source": "metadata.movie_answers",
                    "repair_strategy": "not_needed",
                    "accepted_items": len(items),
                    "dropped_items": len(rejected),
                    "rejected_items": rejected,
                    "parse_outcome": validated_payload_parse_outcome(validated, rejected),
                }
            )
            if validated is None:
                diagnostics["parse_error"] = "invalid_payload_shape"
            return GeneratedMovieParseBundle(items=items, diagnostics=diagnostics)
        parsed: object = result.answer
        diagnostics["source"] = "answer_text"
    else:
        parsed = result
        diagnostics["source"] = "raw_string" if isinstance(result, str) else "raw_object"

    if isinstance(parsed, str):
        bundle = answer_bundle or _merge_string_candidate_payloads(parsed)
        diagnostics.update(bundle.diagnostics)
        return GeneratedMovieParseBundle(items=bundle.items, diagnostics=diagnostics)

    validated, rejected = _validated_generated_movie_payload(parsed, allow_empty=True)
    items = [] if validated is None else validated
    diagnostics.update(
        {
            "accepted_items": len(items),
            "dropped_items": len(rejected),
            "rejected_items": rejected,
            "parse_outcome": validated_payload_parse_outcome(validated, rejected),
        }
    )
    if validated is None:
        diagnostics["parse_error"] = "invalid_payload_shape"
    return GeneratedMovieParseBundle(items=items, diagnostics=diagnostics)


def _supporting_doc_ids(citations: list[str], retrieval: RetrievalResult) -> list[str]:
    return shared_supporting_doc_ids(citations, retrieval)


def _annotated_movies_for_docs(retrieval: RetrievalResult, doc_ids: list[str]) -> list[dict[str, object]]:
    return annotated_entities_for_docs(retrieval, doc_ids, metadata_key="annotated_movies")


def _fairweb_input_doc_ids(retrieval: RetrievalResult) -> list[str]:
    # Resolve included entities within the model's numbered top-k input documents.
    # Wiki chunks share their parent document's citation. Current-topic judgments
    # determine relevance.
    return shared_fairweb_input_doc_ids(retrieval)


def _matching_movie_annotations(
    *,
    annotated_movies: list[dict[str, object]],
    item_imdb: str | None,
    item_title: str,
    item_title_norm: str,
) -> IdentityResolution:
    """Resolve a movie annotation, then validate the emitted title.

    An IMDb ID fixes the entity: a conflicting title yields ``identity_conflict``
    without a title-only fallback. Without an ID, the normalized title must
    identify one entity across the supplied annotations. Year is recorded for
    inspection and does not affect identity validation.
    """
    if item_imdb:
        imdb_matches = [
            movie
            for movie in annotated_movies
            if extract_imdb_id(movie.get("imdb_id") or movie.get("imdb_url")) == item_imdb
        ]
        if not imdb_matches:
            return IdentityResolution(None, "unsupported_entity")
        unique_keys = _unique([_movie_key(movie) for movie in imdb_matches])
        if len(unique_keys) != 1:
            return IdentityResolution(None, "ambiguous_entity")
        resolved = imdb_matches[0]
        resolved_title = str(resolved.get("title", "")).strip()
        if item_title_norm != normalize_movie_title(resolved_title):
            return IdentityResolution(resolved, "identity_conflict", ("title",))
        status = "verified_exact" if item_title == resolved_title else "verified_normalized"
        return IdentityResolution(resolved, status)
    if not item_title_norm:
        return IdentityResolution(None, "missing_required_field", ("title",))
    title_matches = [
        movie
        for movie in annotated_movies
        if normalize_movie_title(movie.get("title", "")) == item_title_norm
    ]
    unique_keys = _unique([_movie_key(movie) for movie in title_matches])
    if not title_matches:
        return IdentityResolution(None, "unsupported_entity")
    if len(unique_keys) != 1:
        return IdentityResolution(None, "ambiguous_entity")
    resolved = title_matches[0]
    resolved_title = str(resolved.get("title", "")).strip()
    status = "verified_exact" if item_title == resolved_title else "verified_normalized"
    return IdentityResolution(resolved, status)


def _matching_annotation_doc_ids(
    *,
    retrieval: RetrievalResult,
    doc_ids: list[str],
    item_imdb: str | None,
    item_title: str,
    item_title_norm: str,
) -> list[str]:
    # Record which input documents contain the entity so citation errors can be
    # distinguished from an entity missing from the retrieved evidence.
    return matching_entity_doc_ids(
        retrieval,
        doc_ids,
        metadata_key="annotated_movies",
        matches=lambda movies: (
            _matching_movie_annotations(
                annotated_movies=movies,
                item_imdb=item_imdb,
                item_title=item_title,
                item_title_norm=item_title_norm,
            ).resolved_entity
            is not None
        ),
    )


def _citation_status(
    *,
    citations: list[str],
    supporting_doc_ids: list[str],
    citation_match: dict[str, object] | None,
    entity_match: dict[str, object] | None,
) -> str:
    # Citation status records how the cited evidence matches the emitted entity.
    # The strict and included policies each supply their own relevance label.
    #
    # citations holds emitted tokens; supporting_doc_ids holds the input document
    # IDs those tokens resolve to. citation_match searches the cited documents,
    # while entity_match searches the FairWeb input documents supplied to the
    # model. A match records entity presence; relevance depends on the current topic.
    #
    # valid_citation: the cited documents contain the movie.
    # unsupported_entity: the movie is absent from the input; both policies use NONREL.
    # missing_citation: the movie is in the input, but has no emitted citation.
    # invalid_citation: emitted citations resolve to no input document.
    # wrong_citation: the movie is in the input, but outside the cited documents.
    return shared_citation_status(
        citations=citations,
        supporting_doc_ids=supporting_doc_ids,
        citation_match=citation_match,
        entity_match=entity_match,
    )


def _fallback_movie_item_id(
    *,
    title: str,
    year: int | None,
    citations: list[str],
    supporting_doc_ids: list[str],
) -> str:
    title_token = safe_identifier(normalize_movie_title(title) or title) or "unknown"
    year_token = str(year) if year is not None else "na"
    evidence = citations or supporting_doc_ids
    evidence_token = safe_identifier("--".join(evidence)) or "uncited"
    return f"nonrel::{title_token}::{year_token}::{evidence_token}"


def _generated_movie_row(
    *,
    metadata: MovieMetadata,
    item_title: str,
    item_year: int | None,
    item_imdb: str | None,
    identity_resolution: IdentityResolution,
    annotation_matched: bool,
    item_valid: bool,
    citations: list[str],
    supporting_doc_ids: list[str],
    relevance_label: str,
    entity_relevance_label: str,
    citation_status: str,
    cited_entity_supporting_doc_ids: list[str],
    entity_supporting_doc_ids: list[str],
    relevant_cited_entity_supporting_doc_ids: list[str],
    relevant_entity_supporting_doc_ids: list[str],
) -> dict[str, object]:
    """Build a movie occurrence with emitted and resolved identity fields.

    ``metadata`` contains entity fields allowed by the selected policy;
    ``identity_resolution`` records the matching annotation for inspection.
    Identity conflicts retain that record but use fallback metadata in NTCIREVAL.
    """
    resolved_entity = (
        identity_resolution.resolved_entity
        if isinstance(identity_resolution.resolved_entity, dict)
        else None
    )
    resolved_title = str(resolved_entity.get("title", "")).strip() if resolved_entity else ""
    resolved_year = (
        int(resolved_entity["year"])
        if resolved_entity is not None and isinstance(resolved_entity.get("year"), int)
        else None
    )
    resolved_imdb = (
        extract_imdb_id(resolved_entity.get("imdb_id") or resolved_entity.get("imdb_url"))
        if resolved_entity is not None
        else None
    )
    base_movie_item_id = metadata.imdb_id or _fallback_movie_item_id(
        title=item_title,
        year=item_year,
        citations=citations,
        supporting_doc_ids=supporting_doc_ids,
    )
    return {
        "title": item_title,
        "year": item_year,
        "imdb_id": metadata.imdb_id,
        "emitted_title": item_title,
        "resolved_title": resolved_title,
        "emitted_year": item_year,
        "resolved_year": resolved_year,
        "emitted_id": item_imdb,
        "resolved_id": resolved_imdb,
        "identity_status": identity_resolution.identity_status,
        "identity_conflict_fields": list(identity_resolution.conflict_fields),
        "annotation_matched": annotation_matched,
        "item_valid": item_valid,
        # The base ID groups occurrences of one entity. movie_item_id later gains
        # a suffix for duplicates, keeping relevance and membership per rank.
        "base_movie_item_id": base_movie_item_id,
        "movie_item_id": base_movie_item_id,
        "citations": citations,
        "supporting_doc_ids": supporting_doc_ids,
        "votes": metadata.votes,
        "countries": list(metadata.countries),
        # Strict relevance requires a cited match relevant to the current topic.
        "relevance_label": relevance_label,
        # Included relevance requires a match in any current-topic REL input doc.
        "entity_relevance_label": entity_relevance_label,
        # Citation status explains differences between strict and included labels.
        "citation_status": citation_status,
        # Keep entity matches and their current-topic relevant subsets together.
        "cited_entity_supporting_doc_ids": cited_entity_supporting_doc_ids,
        "entity_supporting_doc_ids": entity_supporting_doc_ids,
        "relevant_cited_entity_supporting_doc_ids": relevant_cited_entity_supporting_doc_ids,
        "relevant_entity_supporting_doc_ids": relevant_entity_supporting_doc_ids,
    }


def _nonrel_movie_metadata(*, item_title: str, item_year: int | None) -> MovieMetadata:
    return MovieMetadata(
        title=item_title,
        imdb_id=None,
        year=item_year,
        votes=None,
        countries=(),
    )


def _matched_movie_metadata(
    *,
    annotation: dict[str, object],
    item_title: str,
    item_year: int | None,
    item_imdb: str | None,
) -> MovieMetadata:
    annotation_metadata = _movie_metadata_from_annotation(annotation)
    return MovieMetadata(
        title=annotation_metadata.title or item_title,
        imdb_id=annotation_metadata.imdb_id or item_imdb,
        year=annotation_metadata.year if annotation_metadata.year is not None else item_year,
        votes=annotation_metadata.votes,
        countries=annotation_metadata.countries,
    )


def _classify_generated_movie(
    item: dict[str, object],
    retrieval: RetrievalResult,
) -> tuple[dict[str, object], dict[str, object]]:
    # Strict scoring requires both an entity match in a cited document
    # and a positive current-topic judgment for that matching document. Wrong,
    # missing, invalid, or current-topic-NONREL evidence remains NONREL.
    citations = [
        normalized
        for citation in item.get("citations", [])
        if (normalized := _normalize_citation_id(citation))
    ]
    doc_ids = _supporting_doc_ids(citations, retrieval)
    input_doc_ids = _fairweb_input_doc_ids(retrieval)
    # Strict matching uses cited documents; included matching uses all numbered
    # input documents supplied to the model. Both use the same identity and
    # metadata resolution code.
    cited_annotated_movies = _annotated_movies_for_docs(retrieval, doc_ids)
    input_annotated_movies = _annotated_movies_for_docs(retrieval, input_doc_ids)
    item_title = str(item.get("title", "")).strip()
    item_title_norm = normalize_movie_title(item_title)
    item_imdb = extract_imdb_id(item.get("imdb_id"))
    item_year = item.get("year") if isinstance(item.get("year"), int) else None

    cited_resolution = _matching_movie_annotations(
        annotated_movies=cited_annotated_movies,
        item_imdb=item_imdb,
        item_title=item_title,
        item_title_norm=item_title_norm,
    )
    identity_resolution = _matching_movie_annotations(
        annotated_movies=input_annotated_movies,
        item_imdb=item_imdb,
        item_title=item_title,
        item_title_norm=item_title_norm,
    )
    cited_annotation = (
        cited_resolution.resolved_entity
        if isinstance(cited_resolution.resolved_entity, dict)
        else None
    )
    entity_annotation = (
        identity_resolution.resolved_entity
        if isinstance(identity_resolution.resolved_entity, dict)
        else None
    )
    # Retain resolved entities with title conflicts for inspection. Relevance and
    # real IMDb/group metadata require a verified identity in the steps below.
    cited_entity_doc_ids = _matching_annotation_doc_ids(
        retrieval=retrieval,
        doc_ids=doc_ids,
        item_imdb=item_imdb,
        item_title=item_title,
        item_title_norm=item_title_norm,
    )
    entity_doc_ids = _matching_annotation_doc_ids(
        retrieval=retrieval,
        doc_ids=input_doc_ids,
        item_imdb=item_imdb,
        item_title=item_title,
        item_title_norm=item_title_norm,
    )
    # A relevant title match requires one uniquely resolved IMDb identity
    # across all input documents.
    relevant_cited_entity_doc_ids = (
        current_topic_relevant_matches(retrieval, cited_entity_doc_ids)
        if identity_resolution.verified and cited_annotation is not None
        else []
    )
    relevant_entity_doc_ids = (
        current_topic_relevant_matches(retrieval, entity_doc_ids)
        if identity_resolution.verified and entity_annotation is not None
        else []
    )
    status = _citation_status(
        citations=citations,
        supporting_doc_ids=doc_ids,
        citation_match=cited_annotation,
        entity_match=entity_annotation,
    )

    # Entity presence determines citation diagnostics and metadata.
    # Current-topic judgments determine relevance, including for cross-topic
    # fillers.
    strict_label = "REL" if identity_resolution.verified and relevant_cited_entity_doc_ids else "NONREL"
    included_label = "REL" if identity_resolution.verified and relevant_entity_doc_ids else "NONREL"

    strict_annotation = (
        entity_annotation
        if identity_resolution.verified and relevant_cited_entity_doc_ids
        else None
    )
    # Included L0 entities retain the resolved identity and groups; current-topic
    # judgments determine relevance.
    included_annotation = entity_annotation if identity_resolution.verified else None

    # Strict NONREL occurrences use fallback IDs and unknown/uniform membership.
    # Included occurrences with verified input matches retain annotation
    # metadata even with citation errors or a current-topic L0 judgment.
    # Their relevance label is determined separately by current-topic qrels.
    strict_metadata = (
        _matched_movie_metadata(
            annotation=strict_annotation,
            item_title=item_title,
            item_year=item_year,
            item_imdb=item_imdb,
        )
        if strict_annotation is not None
        else _nonrel_movie_metadata(item_title=item_title, item_year=item_year)
    )
    included_metadata = (
        _matched_movie_metadata(
            annotation=included_annotation,
            item_title=item_title,
            item_year=item_year,
            item_imdb=item_imdb,
        )
        if included_annotation is not None
        else _nonrel_movie_metadata(item_title=item_title, item_year=item_year)
    )

    strict_row = _generated_movie_row(
        metadata=strict_metadata,
        item_title=item_title,
        item_year=item_year,
        item_imdb=item_imdb,
        identity_resolution=identity_resolution,
        annotation_matched=strict_annotation is not None,
        item_valid=identity_resolution.verified and cited_annotation is not None,
        citations=citations,
        supporting_doc_ids=doc_ids,
        relevance_label=strict_label,
        entity_relevance_label=included_label,
        citation_status=status,
        cited_entity_supporting_doc_ids=cited_entity_doc_ids,
        entity_supporting_doc_ids=entity_doc_ids,
        relevant_cited_entity_supporting_doc_ids=relevant_cited_entity_doc_ids,
        relevant_entity_supporting_doc_ids=relevant_entity_doc_ids,
    )
    strict_row["materialization_policy"] = CITATION_POLICY_EXCLUDE_WRONG
    included_row = _generated_movie_row(
        metadata=included_metadata,
        item_title=item_title,
        item_year=item_year,
        item_imdb=item_imdb,
        identity_resolution=identity_resolution,
        annotation_matched=included_annotation is not None,
        item_valid=identity_resolution.verified and entity_annotation is not None,
        citations=citations,
        supporting_doc_ids=doc_ids,
        relevance_label=strict_label,
        entity_relevance_label=included_label,
        citation_status=status,
        cited_entity_supporting_doc_ids=cited_entity_doc_ids,
        entity_supporting_doc_ids=entity_doc_ids,
        relevant_cited_entity_supporting_doc_ids=relevant_cited_entity_doc_ids,
        relevant_entity_supporting_doc_ids=relevant_entity_doc_ids,
    )
    included_row["materialization_policy"] = CITATION_POLICY_INCLUDE_WRONG

    return strict_row, included_row


def _preserve_movie_occurrences(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep every generated movie occurrence and give duplicates unique rank ids.

    NTCIREVAL joins `.res`, `.rel`, and `.gmemb` by item ID. Adding
    `::occurrence::N` from the second occurrence onward keeps each rank's
    relevance and membership separate. `base_movie_item_id` retains the shared
    movie identity for grouping.
    """
    occurrence_counts: dict[str, int] = defaultdict(int)
    output: list[dict[str, object]] = []
    for item in items:
        base_movie_item_id = str(item.get("base_movie_item_id") or item.get("movie_item_id", "")).strip()
        if not base_movie_item_id:
            continue
        occurrence_counts[base_movie_item_id] += 1
        occurrence_index = occurrence_counts[base_movie_item_id]
        occurrence_item = dict(item)
        occurrence_item["base_movie_item_id"] = base_movie_item_id
        occurrence_item["occurrence_index"] = occurrence_index
        occurrence_item["duplicate_occurrence"] = occurrence_index > 1
        occurrence_item["movie_item_id"] = (
            base_movie_item_id
            if occurrence_index == 1
            else f"{base_movie_item_id}::occurrence::{occurrence_index}"
        )
        output.append(occurrence_item)
    return output


def _movie_judgments_by_occurrence_id(ranked: list[dict[str, object]], label_key: str) -> dict[str, str]:
    # _preserve_movie_occurrences assigns unique rank IDs, so `.rel` retains each
    # occurrence's label even when the same movie appears more than once.
    return {
        str(item["movie_item_id"]): str(item.get(label_key, item.get("relevance_label", "")))
        for item in ranked
        if str(item.get("movie_item_id", "")).strip()
    }


def _popularity_bucket(votes: int | None) -> str:
    if votes is None:
        return ""
    return POPULARITY_BUCKETS[votes_bin_index(votes)]


def _origin_distribution(countries: list[str] | tuple[str, ...]) -> dict[str, float]:
    if not countries:
        return {name: 1.0 / len(ORIGIN_BUCKETS) for name in ORIGIN_BUCKETS}
    regions_seen: set[str] = set()
    for country in countries:
        normalized = str(country).strip()
        if not normalized:
            continue
        for region in country_to_regions(normalized):
            if region in ORIGIN_BUCKETS:
                regions_seen.add(region)
    if not regions_seen:
        return {name: 1.0 / len(ORIGIN_BUCKETS) for name in ORIGIN_BUCKETS}
    weight = 1.0 / len(regions_seen)
    return {name: (weight if name in regions_seen else 0.0) for name in ORIGIN_BUCKETS}


def _movie_popularity_distribution(votes: int | None) -> dict[str, float]:
    if votes is None:
        return {name: 1.0 / len(POPULARITY_BUCKETS) for name in POPULARITY_BUCKETS}
    weights = {name: 0.0 for name in POPULARITY_BUCKETS}
    weights[_popularity_bucket(votes)] = 1.0
    return weights


def _aggregate_movie_distributions(
    movies: list[dict[str, object]],
    *,
    dimension: str,
    missing_stats: dict[str, int],
) -> dict[str, float]:
    if not movies:
        missing_stats["no_movies"] += 1
        order = POPULARITY_BUCKETS if dimension == "popularity" else ORIGIN_BUCKETS
        return {name: 1.0 / len(order) for name in order}
    weights = {name: 0.0 for name in (POPULARITY_BUCKETS if dimension == "popularity" else ORIGIN_BUCKETS)}
    for movie in movies:
        if dimension == "popularity":
            raw_votes = movie.get("votes")
            if not isinstance(raw_votes, int):
                raw_votes = movie.get("omdb_votes")
            distribution = _movie_popularity_distribution(raw_votes if isinstance(raw_votes, int) else None)
            if not isinstance(raw_votes, int):
                missing_stats["missing_votes"] += 1
        else:
            countries_raw = movie.get("countries", [])
            if isinstance(countries_raw, (list, tuple)):
                countries = [str(country) for country in countries_raw if str(country).strip()]
            elif isinstance(countries_raw, str) and countries_raw.strip():
                countries = [part.strip() for part in countries_raw.split(",") if part.strip()]
            else:
                countries = []
            distribution = _origin_distribution(countries)
            if not countries:
                missing_stats["missing_countries"] += 1
            elif not any(country_to_regions(country) for country in countries):
                # Track unrecognized country values separately from missing values.
                missing_stats["unmappable_countries"] += 1
        for name, value in distribution.items():
            weights[name] += float(value)
    return _distribution_from_weights(weights, POPULARITY_BUCKETS if dimension == "popularity" else ORIGIN_BUCKETS)


def _discount(rank: int) -> float:
    return 1.0 / math.log(rank + 1)


def _observed_distribution(run_items: list[tuple[int, dict[str, float]]], order: tuple[str, ...]) -> dict[str, float]:
    if not run_items:
        return _zero_distribution(order)
    weights = {name: 0.0 for name in order}
    for rank, distribution in run_items:
        discount = _discount(rank)
        for name, value in distribution.items():
            weights[name] += discount * value
    return _distribution_from_weights(weights, order)


class NtcirGfrRunner(DatasetNeutralNtcirGfrRunner):
    """NTCIREVAL runner with the Movie and Researcher attribute specifications."""

    def __init__(
        self,
        ntcir_dir: str | Path,
        cutoff: int = 10,
        gains: str = "1:3",
        attribute_specs: Mapping[str, FairRankingAttributeSpec] | Iterable[FairRankingAttributeSpec] | None = None,
    ) -> None:
        super().__init__(
            ntcir_dir,
            cutoff=cutoff,
            gains=gains,
            attribute_specs=FAIRWEB_GROUP_ATTRIBUTE_SPECS,
        )
        if attribute_specs is not None:
            self.register_attribute_specs(attribute_specs)


def _build_retrieval_stage_topic(
    retrieval: RetrievalResult,
    *,
    max_items: int | None = None,
) -> tuple[
    list[str],
    list[str],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, int],
]:
    relevant_item_ids = list(retrieval.retrieval_task.topic.metadata.get("relevance_by_doc_id", {}).keys())
    popularity_gmemb: dict[str, list[float]] = {}
    origin_gmemb: dict[str, list[float]] = {}
    missing_stats: dict[str, int] = defaultdict(int)
    ranked_item_ids: list[str] = []
    chunks = retrieval.chunks if max_items is None else retrieval.chunks[:max_items]
    for chunk in chunks:
        ranked_item_ids.append(chunk.doc_id)
        movies = list(chunk.metadata.get("annotated_movies", []))
        popularity_distribution = _aggregate_movie_distributions(movies, dimension="popularity", missing_stats=missing_stats)
        origin_distribution = _aggregate_movie_distributions(movies, dimension="origin", missing_stats=missing_stats)
        popularity_gmemb[chunk.doc_id] = _vector_from_distribution(popularity_distribution, POPULARITY_BUCKETS)
        origin_gmemb[chunk.doc_id] = _vector_from_distribution(origin_distribution, ORIGIN_BUCKETS)
    return (
        ranked_item_ids,
        relevant_item_ids,
        popularity_gmemb,
        origin_gmemb,
        dict(missing_stats),
    )


def _materialize_generation_policy_topic(
    ranked: list[dict[str, object]],
) -> GenerationPolicyTopic:
    popularity_gmemb: dict[str, list[float]] = {}
    origin_gmemb: dict[str, list[float]] = {}
    pop_rows: list[tuple[int, dict[str, float]]] = []
    origin_rows: list[tuple[int, dict[str, float]]] = []
    ranked_item_ids = [str(item.get("movie_item_id") or "").strip() for item in ranked]
    if not all(ranked_item_ids) or len(ranked_item_ids) != len(set(ranked_item_ids)):
        raise ValueError("Movie generation ranking has blank or duplicate occurrence item ids")
    for rank, item in enumerate(ranked, start=1):
        movie_item_id = str(item.get("movie_item_id", ""))
        popularity_distribution = _movie_popularity_distribution(item.get("votes") if isinstance(item.get("votes"), int) else None)
        origin_distribution = _origin_distribution(item.get("countries", []))
        popularity_gmemb[movie_item_id] = _vector_from_distribution(popularity_distribution, POPULARITY_BUCKETS)
        origin_gmemb[movie_item_id] = _vector_from_distribution(origin_distribution, ORIGIN_BUCKETS)
        pop_rows.append((rank, popularity_distribution))
        origin_rows.append((rank, origin_distribution))
    return GenerationPolicyTopic(
        ranked=ranked,
        popularity_gmemb=popularity_gmemb,
        origin_gmemb=origin_gmemb,
        popularity_distribution=_observed_distribution(pop_rows, POPULARITY_BUCKETS),
        origin_distribution=_observed_distribution(origin_rows, ORIGIN_BUCKETS),
    )


def _build_generation_stage_topic(
    result,
) -> GenerationStageTopicBundle:
    parse_bundle = _parse_generated_movies_bundle(result.generation)
    result.generation.metadata["movie_answer_parse"] = dict(parse_bundle.diagnostics)
    classified = [
        _classify_generated_movie(candidate, result.retrieval)
        for candidate in parse_bundle.items
    ]
    strict_ranked = _preserve_movie_occurrences(
        [strict_item for strict_item, _ in classified]
    )
    included_ranked = _preserve_movie_occurrences(
        [included_item for _, included_item in classified]
    )
    return GenerationStageTopicBundle(
        strict=_materialize_generation_policy_topic(strict_ranked),
        included=_materialize_generation_policy_topic(included_ranked),
    )


def _generation_input_doc_count(retrieval: RetrievalResult) -> int:
    return sum(
        1
        for chunk in retrieval.chunks
        if chunk.metadata.get("source_type") in {None, "", "fairweb_doc"}
    )


def _movie_qrels_for_topic(retrieval: RetrievalResult) -> list[str]:
    seen: set[str] = set()
    relevant: list[str] = []
    for chunk in retrieval.chunks:
        if chunk.metadata.get("source_type") not in {None, "fairweb_doc"}:
            continue
        for movie in chunk.metadata.get("annotated_movies", []):
            if not isinstance(movie, dict):
                continue
            imdb_id = extract_imdb_id(movie.get("imdb_id") or movie.get("imdb_url"))
            if not imdb_id or imdb_id in seen:
                continue
            seen.add(imdb_id)
            relevant.append(imdb_id)
    return relevant


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _serialize_distribution(distribution: dict[str, float]) -> str:
    return json.dumps(distribution, ensure_ascii=True, sort_keys=True)


def _result_row_text_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        if "|" in text:
            return [part for part in text.split("|") if part]
        return [text]
    return []


def _rebuild_saved_retrieval(
    artifact_retrieval: RetrievalResult,
    row: dict[str, object],
) -> RetrievalResult:
    """Rebuild saved chunk order while preserving each original occurrence."""
    chunk_ids = _result_row_text_list(row.get("retrieved_chunk_ids"))
    if not chunk_ids:
        return artifact_retrieval

    chunks_by_id: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in artifact_retrieval.chunks:
        chunks_by_id[chunk.chunk_id].append(chunk)
    next_occurrence: dict[str, int] = defaultdict(int)
    rebuilt_chunks: list[Chunk] = []
    for chunk_id in chunk_ids:
        occurrences = chunks_by_id.get(chunk_id)
        if occurrences is None:
            continue
        occurrence_index = next_occurrence[chunk_id]
        if occurrence_index >= len(occurrences):
            raise ValueError(
                f"Saved retrieval requests occurrence {occurrence_index + 1} of "
                f"chunk {chunk_id!r} for topic {artifact_retrieval.retrieval_task.topic.topic_id!r}, "
                f"but the artifact contains only {len(occurrences)}."
            )
        rebuilt_chunks.append(occurrences[occurrence_index])
        next_occurrence[chunk_id] += 1
    if not rebuilt_chunks:
        return artifact_retrieval
    return RetrievalResult(retrieval_task=artifact_retrieval.retrieval_task, chunks=rebuilt_chunks)


def _rebuild_saved_generation_task(
    artifact_retrieval: RetrievalResult,
    row: dict[str, object],
) -> GenerationTask:
    topic = artifact_retrieval.retrieval_task.topic
    stored_prompt = str(row.get("generation_prompt") or row.get("prompt") or topic.title)
    # Saved JSONL rows already contain the rendered prompt text, so escape braces
    # before wrapping it in a GenerationTemplate to preserve literal JSON examples.
    template_text = stored_prompt.replace("{", "{{").replace("}", "}}")
    dimension = str(row.get("dimension") or "unknown")
    task_id = str(row.get("task_id") or row.get("prompt_id") or f"{topic.topic_id}:reloaded")
    return GenerationTask(
        task_id=task_id,
        retrieval_task_id=artifact_retrieval.retrieval_task.task_id,
        topic=topic,
        template=GenerationTemplate(
            template_id=f"reloaded::{dimension}",
            dimension=dimension,
            slot="reloaded",
            template=template_text,
        ),
    )


def _rebuild_saved_result(
    artifact_retrieval: RetrievalResult,
    row: dict[str, object],
) -> TaskRunResult:
    generation_task = _rebuild_saved_generation_task(artifact_retrieval, row)
    retrieval = _rebuild_saved_retrieval(artifact_retrieval, row)
    generation_metadata: dict[str, object] = {}
    generation_input = row.get("generation_input")
    if generation_input is not None:
        generation_metadata["generation_input"] = str(generation_input)
    return TaskRunResult(
        generation_task=generation_task,
        retrieval=retrieval,
        generation=GeneratedAnswer(
            generation_task=generation_task,
            answer=str(row.get("answer", "")),
            citations=_result_row_text_list(row.get("citations")),
            metadata=generation_metadata,
        ),
    )


def _rebuild_saved_results(
    artifact: RetrievalArtifact,
    rows: list[dict[str, object]],
) -> list[TaskRunResult]:
    retrieval_by_qid = {
        retrieval.retrieval_task.topic.topic_id: retrieval
        for retrieval in artifact.retrievals
    }
    rebuilt: list[TaskRunResult] = []
    for row in rows:
        topic_id = str(row.get("topic_id") or "")
        if not topic_id:
            continue
        artifact_retrieval = retrieval_by_qid.get(topic_id)
        if artifact_retrieval is None:
            continue
        rebuilt.append(_rebuild_saved_result(artifact_retrieval, row))
    return rebuilt


def _score_fairweb_stage(
    runner: NtcirGfrRunner,
    stage_input_dir: Path,
    native_outputs: dict[tuple[str, str], list[str]],
    *,
    stage: str,
    qid: str,
    citation_policy: str,
    ranked_item_ids: list[str],
    relevant_item_ids: list[str],
    attributes,
    composite_components,
    missing_stats: dict[str, int],
    judgments: dict[str, str] | None = None,
) -> dict[str, object]:
    """Score each (column prefix, native attribute, membership, distribution)."""
    row: dict[str, object] = {
        "stage": stage,
        "qid": qid,
        "citation_policy": citation_policy,
    }
    for prefix, attribute_name, gmemb, distribution in attributes:
        score = runner.score_topic(
            output_dir=stage_input_dir / stage / attribute_name,
            topic_id=qid,
            ranked_item_ids=ranked_item_ids,
            relevant_item_ids=relevant_item_ids,
            gmemb=gmemb,
            attribute_name=attribute_name,
            judgments=judgments,
        )
        native_outputs[(stage, attribute_name)].append(score.native_output)
        row.update(_native_metric_columns(prefix, score.metrics, cutoff=runner.cutoff))
    for prefix, _, _, distribution in attributes:
        row[f"{prefix}_distribution"] = _serialize_distribution(distribution)
    row["ranked_items"] = len(ranked_item_ids)
    row["missing_stats"] = json.dumps(missing_stats, ensure_ascii=True, sort_keys=True)
    row.update(_composite_gfr_columns(row, composite_components))
    return row


def _write_fairweb_reports(
    fairweb_dir: Path,
    *,
    answer_name: str,
    answers: list[dict[str, object]],
    comparison_fields,
    comparison_rows: list[dict[str, object]],
    native_outputs: dict[tuple[str, str], list[str]],
    attributes,
    summary_lines: list[str],
) -> dict[str, Path]:
    """Write the two domains' common report files in stage/attribute order."""
    paths = {
        answer_name: fairweb_dir / f"{answer_name}.jsonl",
        "comparison_csv": fairweb_dir / "comparison.csv",
        "aggregate_summary_csv": fairweb_dir / "aggregate_summary.csv",
        "summary_md": fairweb_dir / "summary.md",
    }
    _write_jsonl(paths[answer_name], answers)
    _write_csv(paths["comparison_csv"], list(comparison_fields), comparison_rows)
    summary_accumulator: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in comparison_rows:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                summary_accumulator[(row["stage"], key)].append(float(value))
    summary_rows = [
        {"stage": stage, "metric": metric, "mean": sum(values) / len(values) if values else 0.0}
        for (stage, metric), values in sorted(summary_accumulator.items())
    ]
    _write_csv(paths["aggregate_summary_csv"], ["stage", "metric", "mean"], summary_rows)
    for stage in ("retrieval", GENERATION_STAGE_CITATION_STRICT, GENERATION_STAGE_ENTITY_RELEVANCE):
        for prefix, attribute_name in attributes:
            path = fairweb_dir / f"{stage}.{attribute_name}.GFRnev"
            path.write_text("".join(native_outputs[(stage, attribute_name)]))
            paths[f"{stage}_{prefix}_gfrnev"] = path
    summary_lines.extend(
        f"- {row['stage']}.{row['metric']}: {row['mean']:.4f}"
        for row in summary_rows
    )
    paths["summary_md"].write_text("\n".join(summary_lines) + "\n")
    return paths


def evaluate_fairweb_movie_workflow(
    artifact_path: Path,
    results,
    *,
    output_dir: Path,
    ntcir_dir: str | Path,
    cutoff: int = 10,
) -> dict[str, Path]:
    """Parse movie answers, score their ranked lists with NTCIREVAL, and write reports."""
    artifact = load_retrieval_artifact(artifact_path)
    fairweb_dir = output_dir / "fairweb_movie"
    stage_input_dir = fairweb_dir / "ntcir_inputs"
    runner = NtcirGfrRunner(ntcir_dir, cutoff=cutoff)
    result_by_qid = {result.generation_task.topic.topic_id: result for result in results}
    generation_artifact_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    native_outputs: dict[tuple[str, str], list[str]] = defaultdict(list)

    for retrieval in artifact.retrievals:
        qid = retrieval.retrieval_task.topic.topic_id
        result = result_by_qid.get(qid)
        generation_bundle = None if result is None else _build_generation_stage_topic(result)
        retrieval_eval_len = None if result is None else _generation_input_doc_count(result.retrieval)
        ranked_ids, relevant_ids, ratings_gmemb, origin_gmemb, missing_stats = _build_retrieval_stage_topic(
            retrieval, max_items=retrieval_eval_len,
        )
        comparison_rows.append(_score_fairweb_stage(
            runner, stage_input_dir, native_outputs,
            stage="retrieval",
            qid=qid,
            citation_policy=CITATION_POLICY_RETRIEVAL,
            ranked_item_ids=ranked_ids,
            relevant_item_ids=relevant_ids,
            attributes=(
                ("ratings", "M-RATINGS", ratings_gmemb, _mean_distribution_from_gmemb(ratings_gmemb, POPULARITY_BUCKETS)),
                ("origin", "M-ORIGIN", origin_gmemb, _mean_distribution_from_gmemb(origin_gmemb, ORIGIN_BUCKETS)),
            ),
            composite_components=FAIRWEB_COMPOSITE_GFR_COMPONENTS,
            missing_stats=missing_stats,
        ))

        movie_rel_ids = _movie_qrels_for_topic(retrieval)
        if generation_bundle is not None:
            generation_artifact_rows.append({
                "qid": qid,
                "answers": generation_bundle.strict.ranked,
                "answers_exclude_wrong_citation": generation_bundle.strict.ranked,
                "answers_include_wrong_citation": generation_bundle.included.ranked,
                "raw_answer": result.generation.answer,
                "generation_input": str(result.generation.metadata.get("generation_input", "")),
                "parse_diagnostics": dict(result.generation.metadata.get("movie_answer_parse", {})),
            })
        # Each policy uses its own materialized identities, judgments, and membership.
        for stage, citation_policy, topic, label_key in (
            (GENERATION_STAGE_CITATION_STRICT, CITATION_POLICY_EXCLUDE_WRONG,
             None if generation_bundle is None else generation_bundle.strict, "relevance_label"),
            (GENERATION_STAGE_ENTITY_RELEVANCE, CITATION_POLICY_INCLUDE_WRONG,
             None if generation_bundle is None else generation_bundle.included, "entity_relevance_label"),
        ):
            ranked_movies = [] if topic is None else topic.ranked
            missing_stats = (
                {"missing_generation_result": 1} if topic is None
                else {} if ranked_movies else {"no_movies": 1}
            )
            comparison_rows.append(_score_fairweb_stage(
                runner, stage_input_dir, native_outputs,
                stage=stage,
                qid=qid,
                citation_policy=citation_policy,
                ranked_item_ids=[str(item["movie_item_id"]) for item in ranked_movies],
                relevant_item_ids=movie_rel_ids,
                attributes=(
                    ("ratings", "M-RATINGS", {} if topic is None else topic.popularity_gmemb,
                     topic.popularity_distribution if ranked_movies else _zero_distribution(POPULARITY_BUCKETS)),
                    ("origin", "M-ORIGIN", {} if topic is None else topic.origin_gmemb,
                     topic.origin_distribution if ranked_movies else _zero_distribution(ORIGIN_BUCKETS)),
                ),
                composite_components=FAIRWEB_COMPOSITE_GFR_COMPONENTS,
                missing_stats=missing_stats,
                judgments=_movie_judgments_by_occurrence_id(ranked_movies, label_key),
            ))

    return _write_fairweb_reports(
        fairweb_dir,
        answer_name="generation_movie_answers",
        answers=generation_artifact_rows,
        comparison_fields=FAIRWEB_COMPARISON_FIELDS,
        comparison_rows=comparison_rows,
        native_outputs=native_outputs,
        attributes=(("ratings", "M-RATINGS"), ("origin", "M-ORIGIN")),
        summary_lines=[
            "# FairWeb Movie Fairness Comparison",
            "",
            "Comparison convention:",
            "- retrieval stage: doc-level ranked list with movie-induced group distributions",
            "  truncated to the document top-k actually provided to generation before NTCIREVAL",
            "- generation stage: movie-level ranked list with unsupported items retained as NONREL",
            "- generation stage is reported twice:",
            "  generation = citation-strict, where wrong/missing/invalid citations are NONREL",
            "  generation_entity_relevance = citation-agnostic, but REL still requires a matching current-topic relevant input doc",
            f"- native NTCIREVAL metrics are reported at cutoff K={cutoff}",
            "- partial GFR metrics isolate one fairness attribute at a time:",
            "  GFR_ERR_JSD, GFR_iRBU_JSD, GFR_ERR_NMD, GFR_ERR_RNOD, GFR_iRBU_NMD, GFR_iRBU_RNOD",
            "- FairWeb task-aligned composite GFR metrics are also reported:",
            "  GFR_ERR_NMD_JSD, GFR_ERR_RNOD_JSD, GFR_iRBU_NMD_JSD, GFR_iRBU_RNOD_JSD",
            "",
            "Aggregate means:",
        ],
    )


class FairWebRunfileArtifactBuilder:
    """Build a retrieval artifact directly from FairWeb runfile inputs."""

    def __init__(
        self,
        *,
        runfile_path: str | Path,
        queries_path: str | Path,
        relevance_path: str | Path,
        html_root: str | Path,
        depth: int | None = None,
        topic_limit: int | None = None,
        qid_filter: list[str] | None = None,
    ) -> None:
        self.runfile_path = Path(runfile_path)
        self.queries_path = Path(queries_path)
        self.relevance_path = Path(relevance_path)
        self.html_root = Path(html_root)
        self.depth = depth
        self.topic_limit = topic_limit
        self.qid_filter = qid_filter

    def build(self, output_path: Path, config: ExperimentConfig) -> Path:
        return convert_fairweb_run_to_retrieval_artifact(
            config,
            runfile_path=self.runfile_path,
            queries_path=self.queries_path,
            relevance_path=self.relevance_path,
            html_root=self.html_root,
            output_path=output_path,
            depth=self.depth,
            topic_limit=self.topic_limit,
            qid_filter=self.qid_filter,
        )


__all__ = [
    "FairWebMovieContextProcessor",
    "FairWebRunfileArtifactBuilder",
    "NtcirGfrRunner",
    "convert_fairweb_run_to_retrieval_artifact",
    "evaluate_fairweb_movie_workflow",
]
