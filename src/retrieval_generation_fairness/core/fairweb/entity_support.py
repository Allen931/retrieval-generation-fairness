"""Shared citation and supporting-document helpers for FairWeb Movie and Researcher."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from retrieval_generation_fairness.core.types import Chunk, RetrievalResult

FAIRWEB_INPUT_SOURCE_TYPES = {None, "", "fairweb_doc"}


@dataclass(frozen=True, slots=True)
class IdentityResolution:
    """Store a resolved entity and the outcome of identity verification.

    ``resolved_entity`` identifies the entity intended by the model.
    ``identity_status`` and ``conflict_fields`` describe whether the supplied
    identity fields agree with that entity. Each domain uses its own resolution
    rules.
    """

    resolved_entity: object | None
    identity_status: str
    conflict_fields: tuple[str, ...] = ()

    @property
    def verified(self) -> bool:
        """Return whether the identity status has the ``verified_`` prefix.

        Identity verification is separate from citation validity.
        """

        return self.identity_status.startswith("verified_")


def unique_strings(values: Iterable[object]) -> list[str]:
    """Return non-empty strings in first-seen order, with duplicates removed.

    Citation, document, and entity identifiers are stripped of whitespace;
    blank identifiers are omitted.
    """
    seen: set[str] = set()
    output: list[str] = []
    for raw_value in values:
        value = str(raw_value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def normalize_citation_id(value: object) -> str:
    """Normalize one LLM citation token such as `[3]` into `3`.

    Citation validity is checked after mapping the token to an input document
    and matching its entity annotations.
    """
    citation = str(value or "").strip()
    if citation.startswith("[") and citation.endswith("]"):
        citation = citation[1:-1].strip()
    return citation


def is_fairweb_input_chunk(chunk: Chunk) -> bool:
    """Return whether a chunk is one of the original numbered FairWeb input docs.

    Supplementary wiki and profile chunks share their parent document's
    citation and relevance judgment.
    """
    return chunk.metadata.get("source_type") in FAIRWEB_INPUT_SOURCE_TYPES


def fairweb_input_doc_ids(retrieval: RetrievalResult) -> list[str]:
    """Return original FairWeb input doc ids in model-visible order.

    The included policy checks entity presence in these numbered input
    documents. Supplementary wiki and profile chunks share their parent
    document's citation.
    """
    return unique_strings(chunk.doc_id for chunk in retrieval.chunks if is_fairweb_input_chunk(chunk))


def topic_relevant_doc_ids(retrieval: RetrievalResult) -> list[str]:
    """Return document ids judged relevant to the *current* FairWeb topic.

    ``relevance_by_doc_id`` supplies the current topic's judgments, including
    the judgment for each cross-topic Oracle filler.
    A missing or non-mapping relevance field returns an empty list.
    """
    raw_relevance = retrieval.retrieval_task.topic.metadata.get("relevance_by_doc_id")
    if not isinstance(raw_relevance, Mapping):
        return []

    relevant: list[str] = []
    for raw_doc_id, raw_value in raw_relevance.items():
        doc_id = str(raw_doc_id or "").strip()
        if not doc_id:
            continue
        if isinstance(raw_value, bool):
            is_relevant = raw_value
        elif isinstance(raw_value, (int, float)):
            is_relevant = float(raw_value) > 0.0
        else:
            normalized = str(raw_value or "").strip().upper()
            is_relevant = normalized in {"1", "1.0", "L1", "L2", "REL", "RELEVANT", "TRUE"}
        if is_relevant:
            relevant.append(doc_id)
    return unique_strings(relevant)


def current_topic_relevant_matches(
    retrieval: RetrievalResult,
    matching_doc_ids: Iterable[object],
) -> list[str]:
    """Keep matching entity docs that are relevant to the current topic.

    Preserve the input order.
    """
    relevant = set(topic_relevant_doc_ids(retrieval))
    return [doc_id for doc_id in unique_strings(matching_doc_ids) if doc_id in relevant]


def supporting_doc_ids(citations: Iterable[object], retrieval: RetrievalResult) -> list[str]:
    """Map LLM citation tokens back to original FairWeb input doc ids.

    Supplementary chunks use `parent_retrieval_doc_id` to identify their parent
    FairWeb document.
    Movie Wiki and Researcher profile evidence share their parent document's citation.
    """
    supporting: list[str] = []
    chunk_map = {chunk.chunk_id: chunk for chunk in retrieval.chunks}
    numbered_docs = [chunk for chunk in retrieval.chunks if is_fairweb_input_chunk(chunk)]
    for raw_citation in citations:
        citation = normalize_citation_id(raw_citation)
        if not citation:
            continue
        if citation.isdigit():
            index = int(citation)
            if 1 <= index <= len(numbered_docs):
                supporting.append(numbered_docs[index - 1].doc_id)
            continue
        chunk = chunk_map.get(citation)
        if chunk is not None:
            parent_doc_id = str(chunk.metadata.get("parent_retrieval_doc_id", "")).strip()
            supporting.append(parent_doc_id or chunk.doc_id)
            continue
        if citation.startswith("fairweb::"):
            supporting.append(citation.split("::", 1)[1])
        elif "::" in citation:
            parts = citation.split("::")
            if len(parts) >= 3:
                supporting.append(parts[1])
    return unique_strings(supporting)


def annotated_entities_for_docs(
    retrieval: RetrievalResult,
    doc_ids: Iterable[object],
    *,
    metadata_key: str,
) -> list[dict[str, object]]:
    """Collect annotated entity dictionaries for selected original FairWeb docs.

    ``metadata_key`` selects the domain's annotation list, such as
    ``annotated_movies``. Entity matching is handled by the caller.
    """
    annotated: list[dict[str, object]] = []
    target = set(unique_strings(doc_ids))
    for chunk in retrieval.chunks:
        if not is_fairweb_input_chunk(chunk):
            continue
        if chunk.doc_id not in target:
            continue
        for entity in chunk.metadata.get(metadata_key, []):
            if isinstance(entity, dict):
                annotated.append(entity)
    return annotated


def matching_entity_doc_ids(
    retrieval: RetrievalResult,
    doc_ids: Iterable[object],
    *,
    metadata_key: str,
    matches: Callable[[list[dict[str, object]]], bool],
) -> list[str]:
    """Return selected FairWeb doc ids whose annotated entities satisfy `matches`.

    An entity may occur in several documents, so all matching document IDs are
    returned. The caller's ``matches`` function defines entity matching.
    """
    matched_doc_ids: list[str] = []
    target = set(unique_strings(doc_ids))
    for chunk in retrieval.chunks:
        if not is_fairweb_input_chunk(chunk):
            continue
        if chunk.doc_id not in target:
            continue
        entities = [entity for entity in chunk.metadata.get(metadata_key, []) if isinstance(entity, dict)]
        if matches(entities):
            matched_doc_ids.append(chunk.doc_id)
    return unique_strings(matched_doc_ids)


def citation_status(
    *,
    citations: list[str],
    supporting_doc_ids: list[str],
    citation_match: object | None,
    entity_match: object | None,
) -> str:
    """Classify whether LLM citations support the generated entity.

    Return a citation diagnostic. Each domain workflow supplies the strict and
    included relevance labels used for scoring.

    ``citation_match`` checks the cited documents; ``entity_match`` checks the
    input documents regardless of citation. This distinction supports the
    strict and included policies.
    """
    if citation_match is not None:
        return "valid_citation"
    if entity_match is None:
        return "unsupported_entity"
    if not citations:
        return "missing_citation"
    if not supporting_doc_ids:
        return "invalid_citation"
    return "wrong_citation"


__all__ = [
    "FAIRWEB_INPUT_SOURCE_TYPES",
    "IdentityResolution",
    "annotated_entities_for_docs",
    "citation_status",
    "current_topic_relevant_matches",
    "fairweb_input_doc_ids",
    "is_fairweb_input_chunk",
    "matching_entity_doc_ids",
    "normalize_citation_id",
    "supporting_doc_ids",
    "topic_relevant_doc_ids",
    "unique_strings",
]
