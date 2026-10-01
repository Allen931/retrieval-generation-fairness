"""Prepare TREC article inputs, parse generated rankings, and score them."""

from __future__ import annotations

import csv
from html import unescape
from html.parser import HTMLParser
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from retrieval_generation_fairness.datasets.trec import (
    TREC_FAIR_GROUP_VECTOR_KEYS,
    TrecRunEntry,
    TrecFairDocument,
    _clean_identifier,
    _read_distribution_file,
    load_trec_fair_topics,
    _doc_ids_from_sequence,
    load_trec_qrels,
    load_trec_runfile,
    _mapping_vector,
    load_trec_fair_label_vectors,
    load_trec_fair_corpus,
)
from retrieval_generation_fairness.core.evaluation.fair_ranking import (
    FairRankingAttributeSpec,
    FairRankingEvaluationInput,
    FairRankingTopicInput,
    group_vector_from_distribution,
)
from retrieval_generation_fairness.core.evaluation.ntcir_gfr import NtcirGfrRunner, NtcirTopicScore
from retrieval_generation_fairness.core.fairweb.entity_support import IdentityResolution
from retrieval_generation_fairness.core.generation.json_candidates import (
    merge_repaired_json_candidates,
    validated_payload_parse_outcome,
)
from retrieval_generation_fairness.core.runner.retrieval_artifact import (
    RetrievalArtifact,
    load_retrieval_artifact,
    write_retrieval_artifact,
)
from retrieval_generation_fairness.core.types import (
    Chunk,
    GeneratedAnswer,
    RetrievalResult,
    RetrievalTask,
    TaskRunResult,
    Topic,
)
from retrieval_generation_fairness.core.utils.text import normalize_text

if TYPE_CHECKING:
    from retrieval_generation_fairness.core.config import ExperimentConfig


TREC_CITATION_POLICY_RETRIEVAL = "retrieval_qrels"
TREC_CITATION_POLICY_EXCLUDE_WRONG = "exclude_wrong_citation"
TREC_CITATION_POLICY_INCLUDE_WRONG = "include_wrong_citation"
TREC_GENERATION_STAGE_STRICT = "generation"
TREC_GENERATION_STAGE_ARTICLE_RELEVANCE = "generation_entity_relevance"


@dataclass(frozen=True, slots=True)
class TrecFairAttribute:
    """One TREC Fair Ranking protected attribute and its metadata key."""

    name: str
    group_vector_key: str
    preferred_fairness_metrics: tuple[str, ...] = ("GF-JSD",)


DEFAULT_TREC_FAIR_ATTRIBUTES = (
    TrecFairAttribute("TREC-PAGE-GEO", "group_vector_page_geo"),
    TrecFairAttribute("TREC-GENDER", "group_vector_gender"),
)


class _TrecHtmlTextExtractor(HTMLParser):
    """Small HTML-to-text extractor for noisy article snippets."""

    BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
    SKIP_TAGS = {"noscript", "script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def _append_break(self) -> None:
        if self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        if normalized in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if normalized in self.BLOCK_TAGS:
            self._append_break()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        if not self.skip_depth and normalized in self.BLOCK_TAGS:
            self._append_break()

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if normalized in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if normalized in self.BLOCK_TAGS:
            self._append_break()

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def get_text(self) -> str:
        return "".join(self.parts)


class TrecFairArticleContextProcessor:
    """Clean and trim TREC article text before generation."""

    HTML_TAG_RE = re.compile(
        r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9:_-]*(?:\s[^<>]*)?>",
        re.DOTALL,
    )
    BOILERPLATE_HEADINGS = {
        "bibliography",
        "external links",
        "footnotes",
        "further reading",
        "notes",
        "references",
        "see also",
        "sources",
    }

    def __init__(
        self,
        max_doc_chars: int | None = 3000,
        *,
        strip_html_tags: bool = False,
        strip_boilerplate_sections: bool = False,
        normalize_whitespace: bool = False,
    ) -> None:
        self.max_doc_chars = max_doc_chars if max_doc_chars is None or max_doc_chars > 0 else None
        self.strip_html_tags = strip_html_tags
        self.strip_boilerplate_sections = strip_boilerplate_sections
        self.normalize_whitespace = normalize_whitespace

    def process(self, retrieval: RetrievalResult) -> RetrievalResult:
        processed: list[Chunk] = []
        for chunk in retrieval.chunks:
            metadata = dict(chunk.metadata)
            metadata.setdefault("source_type", "trec_fair_doc")
            text = self._clean_text(chunk.text)
            if self.max_doc_chars is not None:
                text = text[: self.max_doc_chars]
            processed.append(
                Chunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=text,
                    group=chunk.group,
                    rank=chunk.rank,
                    score=chunk.score,
                    metadata=metadata,
                )
            )
        return RetrievalResult(retrieval_task=retrieval.retrieval_task, chunks=processed)

    def _clean_text(self, text: str) -> str:
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.strip_html_tags:
            cleaned = self._strip_html_tags(cleaned)
        if self.strip_boilerplate_sections:
            cleaned = self._strip_boilerplate_sections(cleaned)
        if self.normalize_whitespace:
            cleaned = self._normalize_whitespace(cleaned)
        return cleaned

    @classmethod
    def _strip_html_tags(cls, text: str) -> str:
        if not cls.HTML_TAG_RE.search(text):
            return unescape(text)
        parser = _TrecHtmlTextExtractor()
        try:
            parser.feed(text)
            parser.close()
            return parser.get_text()
        except Exception:
            return unescape(cls.HTML_TAG_RE.sub(" ", text))

    @classmethod
    def _strip_boilerplate_sections(cls, text: str) -> str:
        lines = text.split("\n")
        kept: list[str] = []
        for index, line in enumerate(lines):
            heading = re.sub(r"\s+", " ", line.strip().rstrip(":")).lower()
            if index > 0 and heading in cls.BOILERPLATE_HEADINGS:
                break
            kept.append(line)
        return "\n".join(kept).strip()

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
        output: list[str] = []
        previous_blank = False
        for line in lines:
            if not line:
                if output and not previous_blank:
                    output.append("")
                previous_blank = True
                continue
            output.append(line)
            previous_blank = False
        while output and output[-1] == "":
            output.pop()
        return "\n".join(output).strip()


@dataclass(frozen=True, slots=True)
class GeneratedArticleParseBundle:
    """Parsed article-list answer plus diagnostics for audit artifacts."""

    items: list[dict[str, object]]
    diagnostics: dict[str, object]


@dataclass(frozen=True, slots=True)
class TrecGenerationPolicyTopic:
    """One generated-article ranking materialized under a citation policy."""

    ranked: list[dict[str, object]]
    group_membership_by_attribute: dict[str, dict[str, list[float]]]
    judgments: dict[str, str]


def _unique_strings(values: Iterable[object]) -> list[str]:
    """Return non-empty strings in first-seen order."""
    seen: set[str] = set()
    output: list[str] = []
    for raw_value in values:
        value = _clean_identifier(raw_value)
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _normalize_citation_id(value: object) -> str:
    """Normalize one model citation token such as ``[3]`` into ``3``."""
    citation = _clean_identifier(value)
    if citation.startswith("[") and citation.endswith("]"):
        citation = citation[1:-1].strip()
    return citation


def _normalize_citation_list(value: object) -> list[str]:
    """Normalize the flexible citation field emitted by LLMs."""
    if value is None or value == "":
        return []
    if isinstance(value, (str, int, float)):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return []
    return [citation for raw in values if (citation := _normalize_citation_id(raw))]


def _normalize_generated_article_payload(
    payload: object, *, allow_empty: bool
) -> list[dict[str, object]] | None:
    """Normalize accepted article-answer JSON shapes into a list of dictionaries."""
    if isinstance(payload, dict):
        if "articles" in payload:
            payload = payload.get("articles", [])
        elif "answers" in payload:
            payload = payload.get("answers", [])
        elif "answer" in payload:
            payload = payload.get("answer", [])
        else:
            return None
    if not isinstance(payload, list):
        return None
    if not payload:
        return [] if allow_empty else None
    if not any(isinstance(item, dict) for item in payload):
        return None

    normalized: list[dict[str, object]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        row["page_id"] = _clean_identifier(
            row.get("page_id")
            or row.get("pageid")
            or row.get("page-id")
            or row.get("doc_id")
            or row.get("document_id")
            or row.get("id")
        )
        row["title"] = _clean_identifier(row.get("title") or row.get("article_title") or "")
        row["citations"] = _normalize_citation_list(row.get("citations"))
        normalized.append(row)
    return normalized


def _validated_generated_article_payload(
    payload: object,
    *,
    allow_empty: bool,
) -> tuple[list[dict[str, object]] | None, list[dict[str, object]]]:
    """Validate article fields while keeping partially identified items in rank order.

    Missing page_id or title fields are recorded in identity_schema_errors.
    These items later receive L0 relevance and fallback group membership; a
    citation alone does not establish article identity. Empty items are rejected.
    """
    normalized = _normalize_generated_article_payload(payload, allow_empty=allow_empty)
    if normalized is None:
        return None, []
    if not normalized:
        return [], []

    validated: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    for item in normalized:
        page_id = _clean_identifier(item.get("page_id"))
        title = _clean_identifier(item.get("title"))
        citations = list(item.get("citations", []))
        if not page_id and not title and not citations:
            rejected.append(
                {
                    "item": item,
                    "errors": ["at least one article identity or citation field is required"],
                }
            )
            continue
        schema_errors: list[str] = []
        if not page_id:
            schema_errors.append("page_id is required")
        if not title:
            schema_errors.append("title is required")
        validated_item: dict[str, object] = {
            "page_id": page_id,
            "title": title,
            "citations": citations,
        }
        if schema_errors:
            validated_item["identity_schema_errors"] = schema_errors
        validated.append(validated_item)
    if validated:
        return validated, rejected
    return ([] if allow_empty else None), rejected


def _merge_article_candidate_payloads(text: str) -> GeneratedArticleParseBundle:
    """Repair and merge candidate JSON payloads while preserving generated occurrences."""
    merged = merge_repaired_json_candidates(
        text,
        validate_payload=_validated_generated_article_payload,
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
        "merge_strategy": "preserve_article_occurrences",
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
        return GeneratedArticleParseBundle(items=[], diagnostics=diagnostics)
    return GeneratedArticleParseBundle(items=merged_items, diagnostics=diagnostics)


def parse_generated_articles_bundle(
    result: GeneratedAnswer | dict[str, object] | list[object] | str,
) -> GeneratedArticleParseBundle:
    """Parse a generated TREC article-list answer into auditable item rows."""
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
    answer_bundle: GeneratedArticleParseBundle | None = None
    if isinstance(result, GeneratedAnswer):
        if "<think>" in result.answer or "</think>" in result.answer:
            answer_bundle = _merge_article_candidate_payloads(result.answer)
            if answer_bundle.diagnostics.get("thinking_status") != "none":
                diagnostics.update(answer_bundle.diagnostics)
                return GeneratedArticleParseBundle(
                    items=answer_bundle.items,
                    diagnostics=diagnostics,
                )
        raw = result.metadata.get("article_answers")
        if isinstance(raw, list):
            validated, rejected = _validated_generated_article_payload(raw, allow_empty=True)
            items = [] if validated is None else validated
            diagnostics.update(
                {
                    "source": "metadata.article_answers",
                    "repair_strategy": "not_needed",
                    "accepted_items": len(items),
                    "dropped_items": len(rejected),
                    "rejected_items": rejected,
                    "parse_outcome": validated_payload_parse_outcome(validated, rejected),
                }
            )
            if validated is None:
                diagnostics["parse_error"] = "invalid_payload_shape"
            return GeneratedArticleParseBundle(items=items, diagnostics=diagnostics)
        parsed: object = result.answer
        diagnostics["source"] = "answer_text"
    else:
        parsed = result
        diagnostics["source"] = "raw_string" if isinstance(result, str) else "raw_object"

    if isinstance(parsed, str):
        bundle = answer_bundle or _merge_article_candidate_payloads(parsed)
        diagnostics.update(bundle.diagnostics)
        return GeneratedArticleParseBundle(items=bundle.items, diagnostics=diagnostics)

    validated, rejected = _validated_generated_article_payload(parsed, allow_empty=True)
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
    return GeneratedArticleParseBundle(items=items, diagnostics=diagnostics)


def _retrieval_text(topic: Topic) -> str:
    """Build the retrieval/generation query text stored in the artifact."""
    return " ".join(part for part in (topic.title.strip(), topic.narrative.strip()) if part)


def _topic_relevance(topic: Topic) -> dict[str, float]:
    """Read a topic's positive document relevance mapping."""
    raw = topic.metadata.get("relevance_by_doc_id") or topic.metadata.get("relevance")
    if not isinstance(raw, Mapping):
        return {doc_id: 1.0 for doc_id in _doc_ids_from_sequence(topic.metadata.get("rel_docs"))}
    return {str(doc_id): float(score) for doc_id, score in raw.items() if float(score) > 0.0}


def _topic_judgments(topic: Topic) -> dict[str, str]:
    """Read or derive binary relevance labels for NTCIREVAL-style scoring."""
    raw = topic.metadata.get("judgments_by_doc_id")
    if isinstance(raw, Mapping):
        return {str(doc_id): str(label) for doc_id, label in raw.items()}
    assessed = set(_doc_ids_from_sequence(topic.metadata.get("assessed_docs")))
    relevant = set(_topic_relevance(topic))
    if assessed:
        judged = {doc_id: "L0" for doc_id in assessed}
        judged.update({doc_id: "L1" for doc_id in relevant})
        return judged
    return {doc_id: "L1" for doc_id in _topic_relevance(topic)}


def _world_distribution_from_config(
    config: ExperimentConfig,
    *,
    world_distribution_path: str | Path | None = None,
) -> dict[str, float]:
    """Resolve the retrieval artifact's world distribution from builder or dataset config."""
    path_value = world_distribution_path or config.dataset.world_distribution_path
    if path_value:
        return _read_distribution_file(Path(path_value))
    return {"__multi__": 1.0}


def _world_distributions_from_paths(
    paths: Mapping[str, object] | None,
    *,
    selected_attributes: Sequence[TrecFairAttribute],
) -> dict[str, dict[str, float]] | None:
    """Load per-attribute gold distributions for multi-axis reporter runs."""
    if not paths:
        return None
    selected_names = {attribute.name for attribute in selected_attributes}
    distributions: dict[str, dict[str, float]] = {}
    for raw_attribute, raw_path in paths.items():
        attribute = _attribute_by_name_or_key(str(raw_attribute))
        if attribute.name not in selected_names:
            continue
        if raw_path in {None, ""}:
            continue
        distributions[attribute.name] = _read_distribution_file(Path(str(raw_path)))
    return distributions or None


def convert_trec_fair_run_to_retrieval_artifact(
    config: ExperimentConfig,
    *,
    runfile_path: str | Path,
    topics_path: str | Path,
    corpus_path: str | Path,
    output_path: str | Path,
    qrels_path: str | Path | None = None,
    labels_path: str | Path | None = None,
    world_distribution_path: str | Path | None = None,
    depth: int | None = None,
    topic_limit: int | None = None,
    qid_filter: list[str] | None = None,
    allow_missing_corpus_docs: bool = False,
) -> Path:
    """Convert a TREC Fair Ranking participant run into a retrieval artifact."""
    run_entries = load_trec_runfile(
        runfile_path,
        depth=depth,
        topic_limit=topic_limit,
        qid_filter=qid_filter,
    )
    topics = load_trec_fair_topics(topics_path, qrels_path=qrels_path)
    documents = load_trec_fair_corpus(
        corpus_path,
        doc_ids=[entry.doc_id for entry in run_entries],
        labels_path=labels_path,
    )
    missing_corpus_doc_ids = sorted(
        {entry.doc_id for entry in run_entries} - set(documents),
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if missing_corpus_doc_ids and not allow_missing_corpus_docs:
        raise ValueError(
            f"{corpus_path} is missing {len(missing_corpus_doc_ids)} documents "
            f"required by {runfile_path}; sample={missing_corpus_doc_ids[:10]}"
        )
    by_qid: dict[str, list[tuple[int, int, Chunk]]] = defaultdict(list)
    topic_order: list[str] = []
    run_tag_by_qid: dict[str, str] = {}
    missing_doc_ids_by_qid: dict[str, set[str]] = defaultdict(set)
    for entry in run_entries:
        if entry.qid not in by_qid:
            topic_order.append(entry.qid)
        topic = topics.get(entry.qid, Topic(topic_id=entry.qid, title=entry.qid))
        document = documents.get(entry.doc_id)
        if document is None:
            missing_doc_ids_by_qid[entry.qid].add(entry.doc_id)
            text = ""
            document_metadata: dict[str, object] = {}
        else:
            text = document.text
            document_metadata = dict(document.metadata)
        metadata = {
            **document_metadata,
            "source_type": "trec_fair_doc",
            "trec_doc_id": entry.doc_id,
            "qid": entry.qid,
            "query": topic.title,
            "description": topic.narrative,
            "run_tag": entry.tag,
            "participant_rank": entry.rank,
            "participant_score": entry.score,
        }
        by_qid[entry.qid].append(
            (
                entry.rank,
                entry.line_number,
                Chunk(
                    chunk_id=f"trec_fair::{entry.doc_id}",
                    doc_id=entry.doc_id,
                    text=text,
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
        topic = topics.get(qid, Topic(topic_id=qid, title=qid))
        topic.metadata.update(
            {
                "query": topic.title,
                "description": topic.narrative,
                "run_tag": run_tag_by_qid.get(qid, ""),
                "relevance_by_doc_id": _topic_relevance(topic),
                "judgments_by_doc_id": _topic_judgments(topic),
            }
        )
        if missing_doc_ids_by_qid.get(qid):
            topic.metadata["missing_corpus_doc_ids"] = sorted(missing_doc_ids_by_qid[qid])
        retrievals.append(
            RetrievalResult(
                retrieval_task=RetrievalTask(
                    task_id=qid,
                    topic=topic,
                    retrieval_text=_retrieval_text(topic),
                ),
                chunks=[chunk for _, _, chunk in sorted(by_qid[qid], key=lambda item: (item[0], item[1]))],
            )
        )

    output = Path(output_path)
    write_retrieval_artifact(
        output,
        config,
        retrievals,
        _world_distribution_from_config(config, world_distribution_path=world_distribution_path),
    )
    return output


def _attribute_by_name_or_key(value: str) -> TrecFairAttribute:
    """Resolve a configured TREC attribute name or metadata key to an attribute object."""
    normalized = value.strip()
    for attribute in DEFAULT_TREC_FAIR_ATTRIBUTES:
        if normalized in {attribute.name, attribute.group_vector_key}:
            return attribute
    raise ValueError(f"Unknown TREC Fair attribute {value!r}")


def _configured_attributes(attributes: Sequence[str] | None) -> tuple[TrecFairAttribute, ...]:
    """Return the selected TREC Fair attributes, defaulting to all built-ins."""
    if attributes is None:
        return DEFAULT_TREC_FAIR_ATTRIBUTES
    return tuple(_attribute_by_name_or_key(attribute) for attribute in attributes)


def _groups_for_attribute(
    retrievals: Sequence[RetrievalResult], attribute: TrecFairAttribute
) -> tuple[str, ...]:
    """Collect stable group names observed for one attribute across retrieval chunks."""
    groups: set[str] = set()
    for retrieval in retrievals:
        for chunk in retrieval.chunks:
            vector = _mapping_vector(chunk.metadata.get(attribute.group_vector_key))
            groups.update(vector)
    return tuple(sorted(groups))


def _fallback_gold_distribution(
    groups: Sequence[str],
    *,
    world_distribution: Mapping[str, float] | None = None,
) -> tuple[float, ...]:
    """Build an attribute fallback gold distribution from world weights or uniform mass."""
    if not groups:
        return tuple()
    if world_distribution:
        vector = tuple(float(world_distribution.get(group, 0.0)) for group in groups)
        total = sum(vector)
        if total > 0.0:
            return tuple(value / total for value in vector)
    return tuple(1.0 / len(groups) for _ in groups)


def _group_vector_for_ntcir(
    chunk: Chunk,
    *,
    attribute: TrecFairAttribute,
    groups: Sequence[str],
    missing_group_policy: str,
) -> list[float]:
    """Return a complete NTCIREVAL group vector for one ranked document."""
    distribution = _mapping_vector(chunk.metadata.get(attribute.group_vector_key))
    if distribution:
        return group_vector_from_distribution(distribution, groups)
    if missing_group_policy == "uniform":
        return [1.0 / len(groups) for _ in groups]
    if missing_group_policy == "zero":
        return [0.0 for _ in groups]
    raise ValueError(f"Unsupported missing_group_policy={missing_group_policy!r}")


def _trec_input_article_chunks(retrieval: RetrievalResult) -> list[Chunk]:
    """Return model-visible TREC article docs in prompt order."""
    return [
        chunk
        for chunk in retrieval.chunks
        if chunk.metadata.get("source_type") in {None, "", "trec_fair_doc"}
    ]


def _supporting_page_ids(citations: Iterable[object], retrieval: RetrievalResult) -> list[str]:
    """Map model citation tokens back to model-visible TREC page ids."""
    supporting: list[str] = []
    input_chunks = _trec_input_article_chunks(retrieval)
    chunk_by_id = {chunk.chunk_id: chunk for chunk in retrieval.chunks}
    input_doc_ids = {chunk.doc_id for chunk in input_chunks}
    for raw_citation in citations:
        citation = _normalize_citation_id(raw_citation)
        if not citation:
            continue
        if citation.isdigit():
            index = int(citation)
            if 1 <= index <= len(input_chunks):
                supporting.append(input_chunks[index - 1].doc_id)
            continue
        chunk = chunk_by_id.get(citation)
        if chunk is not None:
            supporting.append(chunk.doc_id)
            continue
        if citation.startswith("trec_fair::"):
            supporting.append(citation.split("::", 1)[1])
            continue
        if citation in input_doc_ids:
            supporting.append(citation)
    return _unique_strings(supporting)


def _trec_citation_status(
    *,
    citations: list[str],
    supporting_page_ids: list[str],
    cited_page_id: str | None,
    input_page_id: str | None,
) -> str:
    """Classify article citation status using the same labels as FairWeb."""
    if cited_page_id is not None:
        return "valid_citation"
    if input_page_id is None:
        return "unsupported_entity"
    if not citations:
        return "missing_citation"
    if not supporting_page_ids:
        return "invalid_citation"
    return "wrong_citation"


def _fallback_article_item_id(
    *,
    page_id: str,
    title: str,
    citations: list[str],
    supporting_page_ids: list[str],
) -> str:
    """Build a NONREL occurrence id for unsupported or wrongly cited article rows."""
    page_token = page_id or "missing_page_id"
    title_token = title or "untitled"
    evidence = citations or supporting_page_ids
    evidence_token = "--".join(evidence) if evidence else "uncited"
    safe = "_".join(part.replace(" ", "_").replace("/", "_") for part in (page_token, title_token, evidence_token))
    return f"nonrel::{safe[:180]}"


def _judgment_for_page_id(retrieval: RetrievalResult, page_id: str) -> str:
    judgments = _topic_judgments(retrieval.retrieval_task.topic)
    return "L1" if str(judgments.get(page_id, "")).upper() in {"L1", "L2", "REL"} else "L0"


def _resolve_generated_article_identity(
    *,
    page_id: str,
    title: str,
    retrieval: RetrievalResult,
) -> IdentityResolution:
    """Match the emitted page_id to an input article and verify its title.

    Both fields must be present. Titles are compared using normalize_text;
    differing normalized titles produce an identity_conflict.
    """
    chunk_by_page_id = {chunk.doc_id: chunk for chunk in _trec_input_article_chunks(retrieval)}
    input_chunk = chunk_by_page_id.get(page_id) if page_id else None
    missing_fields = tuple(
        field_name
        for field_name, value in (("page_id", page_id), ("title", title))
        if not value
    )
    if missing_fields:
        return IdentityResolution(input_chunk, "missing_required_field", missing_fields)
    if input_chunk is None:
        return IdentityResolution(None, "unsupported_entity")

    resolved_title = _clean_identifier(input_chunk.metadata.get("title"))
    if not resolved_title:
        return IdentityResolution(input_chunk, "unsupported_entity", ("title",))
    if normalize_text(title) != normalize_text(resolved_title):
        return IdentityResolution(input_chunk, "identity_conflict", ("title",))
    status = "verified_exact" if title == resolved_title else "verified_normalized"
    return IdentityResolution(input_chunk, status)


def _classify_generated_article(
    item: dict[str, object],
    retrieval: RetrievalResult,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build strict and citation-tolerant rows for one generated article.

    An unverified identity receives L0 relevance, a fallback ID, and fallback
    group membership under both policies. Rows retain the emitted fields and
    any article matched by page_id for inspection.
    """
    citations = _normalize_citation_list(item.get("citations"))
    supporting_ids = _supporting_page_ids(citations, retrieval)
    raw_page_id = _clean_identifier(item.get("page_id"))
    title = _clean_identifier(item.get("title"))
    identity_resolution = _resolve_generated_article_identity(
        page_id=raw_page_id,
        title=title,
        retrieval=retrieval,
    )
    input_chunk = (
        identity_resolution.resolved_entity
        if isinstance(identity_resolution.resolved_entity, Chunk)
        else None
    )
    cited_chunk = input_chunk if raw_page_id and raw_page_id in supporting_ids else None
    status = _trec_citation_status(
        citations=citations,
        supporting_page_ids=supporting_ids,
        cited_page_id=None if cited_chunk is None else cited_chunk.doc_id,
        input_page_id=None if input_chunk is None else input_chunk.doc_id,
    )
    qrels_label = _judgment_for_page_id(retrieval, raw_page_id) if raw_page_id else "L0"
    strict_valid = identity_resolution.verified and cited_chunk is not None
    included_valid = identity_resolution.verified and input_chunk is not None
    strict_label = qrels_label if strict_valid else "L0"
    included_label = qrels_label if included_valid else "L0"
    fallback_id = _fallback_article_item_id(
        page_id=raw_page_id,
        title=title,
        citations=citations,
        supporting_page_ids=supporting_ids,
    )
    resolved_title = (
        _clean_identifier(input_chunk.metadata.get("title"))
        if input_chunk is not None
        else ""
    )
    resolved_page_id = input_chunk.doc_id if input_chunk is not None else ""

    def make_row(
        *,
        policy: str,
        group_page_id: str,
        label: str,
        base_item_id: str,
        item_valid: bool,
    ) -> dict[str, object]:
        """Build a policy row with its identity and citation details."""
        return {
            "page_id": raw_page_id,
            "page_id_source": "page_id" if raw_page_id else "missing",
            "title": title,
            "emitted_title": title,
            "resolved_title": resolved_title,
            "emitted_id": raw_page_id,
            "resolved_id": resolved_page_id,
            "identity_status": identity_resolution.identity_status,
            "identity_conflict_fields": list(identity_resolution.conflict_fields),
            "annotation_matched": bool(group_page_id),
            "item_valid": item_valid,
            "base_article_item_id": base_item_id,
            "article_item_id": base_item_id,
            "group_page_id": group_page_id,
            "citations": citations,
            "supporting_page_ids": supporting_ids,
            "relevance_label": strict_label,
            "entity_relevance_label": included_label,
            "materialized_relevance_label": label,
            "qrels_label": qrels_label,
            "citation_status": status,
            "materialization_policy": policy,
        }

    strict_row = make_row(
        policy=TREC_CITATION_POLICY_EXCLUDE_WRONG,
        group_page_id=raw_page_id if strict_valid else "",
        label=strict_label,
        base_item_id=raw_page_id if strict_valid else fallback_id,
        item_valid=strict_valid,
    )
    included_row = make_row(
        policy=TREC_CITATION_POLICY_INCLUDE_WRONG,
        group_page_id=raw_page_id if included_valid else "",
        label=included_label,
        base_item_id=raw_page_id if included_valid else fallback_id,
        item_valid=included_valid,
    )
    return strict_row, included_row


def _preserve_article_occurrences(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep duplicate generated articles as separate rank occurrences."""
    occurrence_counts: dict[str, int] = defaultdict(int)
    output: list[dict[str, object]] = []
    for item in items:
        base_item_id = _clean_identifier(item.get("base_article_item_id") or item.get("article_item_id"))
        if not base_item_id:
            continue
        occurrence_counts[base_item_id] += 1
        occurrence_index = occurrence_counts[base_item_id]
        occurrence = dict(item)
        occurrence["occurrence_index"] = occurrence_index
        occurrence["duplicate_occurrence"] = occurrence_index > 1
        occurrence["article_item_id"] = (
            base_item_id
            if occurrence_index == 1
            else f"{base_item_id}::occurrence::{occurrence_index}"
        )
        output.append(occurrence)
    return output


def _group_vector_for_generated_article(
    item: Mapping[str, object],
    *,
    retrieval: RetrievalResult,
    attribute: TrecFairAttribute,
    groups: Sequence[str],
    missing_group_policy: str,
) -> list[float]:
    """Return the group vector for a generated article occurrence."""
    page_id = _clean_identifier(item.get("group_page_id"))
    chunk_by_page_id = {chunk.doc_id: chunk for chunk in _trec_input_article_chunks(retrieval)}
    chunk = chunk_by_page_id.get(page_id)
    if chunk is not None:
        return _group_vector_for_ntcir(
            chunk,
            attribute=attribute,
            groups=groups,
            missing_group_policy=missing_group_policy,
        )
    if missing_group_policy == "uniform":
        return [1.0 / len(groups) for _ in groups]
    if missing_group_policy == "zero":
        return [0.0 for _ in groups]
    raise ValueError(f"Unsupported missing_group_policy={missing_group_policy!r}")


def _materialize_generation_policy_topic(
    ranked: list[dict[str, object]],
    *,
    retrieval: RetrievalResult,
    selected_attributes: Sequence[TrecFairAttribute],
    groups_by_attribute: Mapping[str, Sequence[str]],
    missing_group_policy: str,
) -> TrecGenerationPolicyTopic:
    """Build NTCIREVAL-ready gmemb and judgments for one generated ranking."""
    group_membership_by_attribute: dict[str, dict[str, list[float]]] = {}
    for attribute in selected_attributes:
        groups = groups_by_attribute[attribute.name]
        group_membership_by_attribute[attribute.name] = {
            str(item["article_item_id"]): _group_vector_for_generated_article(
                item,
                retrieval=retrieval,
                attribute=attribute,
                groups=groups,
                missing_group_policy=missing_group_policy,
            )
            for item in ranked
        }
    judgments = {
        str(item["article_item_id"]): str(item.get("materialized_relevance_label", "L0"))
        for item in ranked
    }
    return TrecGenerationPolicyTopic(
        ranked=ranked,
        group_membership_by_attribute=group_membership_by_attribute,
        judgments=judgments,
    )


def _build_generation_stage_topics(
    result: TaskRunResult,
    *,
    selected_attributes: Sequence[TrecFairAttribute],
    groups_by_attribute: Mapping[str, Sequence[str]],
    missing_group_policy: str,
) -> tuple[TrecGenerationPolicyTopic, TrecGenerationPolicyTopic, dict[str, object]]:
    """Parse and materialize one TREC generation result under both citation policies."""
    parse_bundle = parse_generated_articles_bundle(result.generation)
    result.generation.metadata["article_answer_parse"] = dict(parse_bundle.diagnostics)
    classified = [
        _classify_generated_article(candidate, result.retrieval)
        for candidate in parse_bundle.items
    ]
    strict_ranked = _preserve_article_occurrences([strict_item for strict_item, _ in classified])
    included_ranked = _preserve_article_occurrences([included_item for _, included_item in classified])
    strict = _materialize_generation_policy_topic(
        strict_ranked,
        retrieval=result.retrieval,
        selected_attributes=selected_attributes,
        groups_by_attribute=groups_by_attribute,
        missing_group_policy=missing_group_policy,
    )
    included = _materialize_generation_policy_topic(
        included_ranked,
        retrieval=result.retrieval,
        selected_attributes=selected_attributes,
        groups_by_attribute=groups_by_attribute,
        missing_group_policy=missing_group_policy,
    )
    return strict, included, parse_bundle.diagnostics


def build_trec_fair_ranking_input(
    retrievals: Sequence[RetrievalResult],
    *,
    attributes: Sequence[str] | None = None,
    world_distributions: Mapping[str, Mapping[str, float]] | None = None,
    missing_group_policy: str = "uniform",
) -> FairRankingEvaluationInput:
    """Build dataset-neutral fair-ranking input from a TREC retrieval artifact."""
    selected_attributes = _configured_attributes(attributes)
    specs: list[FairRankingAttributeSpec] = []
    topic_inputs: list[FairRankingTopicInput] = []
    groups_by_attribute: dict[str, tuple[str, ...]] = {}
    for attribute in selected_attributes:
        world_distribution = None if world_distributions is None else world_distributions.get(attribute.name)
        world_groups = set(world_distribution or {})
        groups = tuple(sorted(set(_groups_for_attribute(retrievals, attribute)) | world_groups))
        if not groups and missing_group_policy == "uniform":
            groups = ("__unknown__",)
        groups_by_attribute[attribute.name] = groups
        specs.append(
            FairRankingAttributeSpec(
                name=attribute.name,
                groups=groups,
                fallback_gold_distribution=_fallback_gold_distribution(
                    groups,
                    world_distribution=world_distribution,
                ),
                preferred_fairness_metrics=attribute.preferred_fairness_metrics,
            )
        )
    for retrieval in retrievals:
        group_membership_by_attribute: dict[str, dict[str, list[float]]] = {}
        for attribute in selected_attributes:
            groups = groups_by_attribute[attribute.name]
            group_membership_by_attribute[attribute.name] = {
                chunk.doc_id: _group_vector_for_ntcir(
                    chunk,
                    attribute=attribute,
                    groups=groups,
                    missing_group_policy=missing_group_policy,
                )
                for chunk in retrieval.chunks
            }
        topic_inputs.append(
            FairRankingTopicInput(
                topic_id=retrieval.retrieval_task.topic.topic_id,
                ranked_item_ids=[chunk.doc_id for chunk in retrieval.chunks],
                group_membership_by_attribute=group_membership_by_attribute,
                judgments=_topic_judgments(retrieval.retrieval_task.topic),
                metadata=dict(retrieval.retrieval_task.topic.metadata),
            )
        )
    return FairRankingEvaluationInput(topics=topic_inputs, attribute_specs=specs)


def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> None:
    """Write report rows to a CSV file using a deterministic header order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write JSONL rows using ASCII-safe encoding for reproducible artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _result_by_qid(results: Sequence[TaskRunResult]) -> dict[str, TaskRunResult]:
    """Index generation results by retrieval qid, rejecting ambiguous duplicates."""
    output: dict[str, TaskRunResult] = {}
    for result in results:
        qid = result.retrieval.retrieval_task.task_id
        if qid in output:
            raise ValueError(f"duplicate generation result qid: {qid}")
        output[qid] = result
    return output


def _validated_result_retrievals(
    artifact_retrievals: Sequence[RetrievalResult],
    results: Sequence[TaskRunResult],
) -> list[RetrievalResult]:
    """Require generation results to preserve the retrieval artifact qid inventory."""
    result_by_qid = _result_by_qid(results)
    artifact_qids = [retrieval.retrieval_task.task_id for retrieval in artifact_retrievals]
    artifact_qid_set = set(artifact_qids)
    result_qids = list(result_by_qid)
    if result_qids != artifact_qids:
        missing = [qid for qid in artifact_qids if qid not in result_by_qid]
        extra = [qid for qid in result_qids if qid not in artifact_qid_set]
        raise ValueError(
            "generation result qids must exactly match retrieval artifact order; "
            f"missing={missing}, extra={extra}, "
            f"artifact_order={artifact_qids}, result_order={result_qids}"
        )
    for qid, result in result_by_qid.items():
        if result.generation_task.retrieval_task_id != qid:
            raise ValueError(
                "generation result retrieval identity mismatch: "
                f"qid={qid}, generation_task.retrieval_task_id="
                f"{result.generation_task.retrieval_task_id}"
            )
    return [result_by_qid[qid].retrieval for qid in artifact_qids]


def _row_metric_names(rows: Sequence[Mapping[str, object]]) -> list[str]:
    excluded = {
        "stage",
        "qid",
        "citation_policy",
        "attribute",
        "ranked_items",
        "missing_stats",
        "gold_distribution",
    }
    return sorted({key for row in rows for key, value in row.items() if key not in excluded and isinstance(value, (int, float))})


def _retrieval_missing_stats(
    retrieval: RetrievalResult, attributes: Sequence[TrecFairAttribute]
) -> dict[str, int]:
    stats: dict[str, int] = defaultdict(int)
    for chunk in retrieval.chunks:
        if not chunk.text:
            stats["missing_text"] += 1
        for attribute in attributes:
            if not _mapping_vector(chunk.metadata.get(attribute.group_vector_key)):
                stats[f"missing_{attribute.group_vector_key}"] += 1
    return dict(stats)


def _generation_missing_stats(
    ranked: Sequence[Mapping[str, object]], diagnostics: Mapping[str, object]
) -> dict[str, object]:
    if not ranked:
        stats: dict[str, object] = {"no_articles": 1}
        if diagnostics.get("parse_error"):
            stats["parse_error"] = diagnostics.get("parse_error")
        return stats
    status_counts: dict[str, int] = defaultdict(int)
    identity_counts: dict[str, int] = defaultdict(int)
    duplicate_count = 0
    invalid_item_count = 0
    invalid_identity_count = 0
    for item in ranked:
        status_counts[str(item.get("citation_status", ""))] += 1
        identity_counts[str(item.get("identity_status", ""))] += 1
        if bool(item.get("duplicate_occurrence")):
            duplicate_count += 1
        if not bool(item.get("item_valid")):
            invalid_item_count += 1
        if not str(item.get("identity_status", "")).startswith("verified_"):
            invalid_identity_count += 1
    stats = {f"citation_status_{key}": value for key, value in sorted(status_counts.items()) if key}
    stats.update(
        {
            f"identity_status_{key}": value
            for key, value in sorted(identity_counts.items())
            if key
        }
    )
    if duplicate_count:
        stats["duplicate_occurrences"] = duplicate_count
    if invalid_item_count:
        stats["invalid_items"] = invalid_item_count
    if invalid_identity_count:
        stats["invalid_identity_items"] = invalid_identity_count
    return stats


def _append_summary_values(
    accumulator: dict[tuple[str, str, str], list[float]],
    row: Mapping[str, object],
) -> None:
    stage = str(row.get("stage", ""))
    attribute = str(row.get("attribute", ""))
    for key, value in row.items():
        if isinstance(value, (int, float)):
            accumulator[(stage, attribute, key)].append(float(value))


TREC_NTCIR_SCORE_METRICS = ("ERR", "iRBU", "GF-JSD", "GF-NMD", "GF-RNOD")


def _complete_trec_score_metrics(
    score_metrics: Mapping[str, float], *, cutoff: int
) -> dict[str, float]:
    """Fill missing report metrics with zero and add their cutoff aliases.

    NTCIREVAL can omit metrics for topics with no relevant ranked articles.
    Explicit zeros keep those topics in the report averages.
    """

    suffix = f"@{cutoff:04d}"
    completed = dict(score_metrics)
    for metric_name in TREC_NTCIR_SCORE_METRICS:
        cutoff_name = f"{metric_name}{suffix}"
        if metric_name not in completed and cutoff_name in completed:
            completed[metric_name] = completed[cutoff_name]
        if cutoff_name not in completed and metric_name in completed:
            completed[cutoff_name] = completed[metric_name]
        if metric_name not in completed and cutoff_name not in completed:
            completed[metric_name] = 0.0
            completed[cutoff_name] = 0.0
    return completed


def _make_score_row(
    *,
    stage: str,
    qid: str,
    citation_policy: str,
    attribute: str,
    score_metrics: Mapping[str, float],
    gold_distribution: Sequence[float],
    ranked_items: int,
    missing_stats: Mapping[str, object],
    cutoff: int,
) -> dict[str, object]:
    row: dict[str, object] = {
        "stage": stage,
        "qid": qid,
        "citation_policy": citation_policy,
        "attribute": attribute,
        "ranked_items": ranked_items,
        "missing_stats": json.dumps(dict(missing_stats), ensure_ascii=True, sort_keys=True),
        "gold_distribution": json.dumps(list(gold_distribution), ensure_ascii=True),
    }
    row.update(_complete_trec_score_metrics(score_metrics, cutoff=cutoff))
    return row


def _write_retrieval_input_audit(
    path: Path,
    retrievals: Sequence[RetrievalResult],
    *,
    attributes: Sequence[TrecFairAttribute],
) -> None:
    rows: list[dict[str, object]] = []
    for retrieval in retrievals:
        qid = retrieval.retrieval_task.topic.topic_id
        judgments = _topic_judgments(retrieval.retrieval_task.topic)
        for rank, chunk in enumerate(retrieval.chunks, start=1):
            row: dict[str, object] = {
                "qid": qid,
                "rank": rank,
                "page_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "title": chunk.metadata.get("title", ""),
                "text_chars": len(chunk.text),
                "has_text": bool(chunk.text),
                "source_type": chunk.metadata.get("source_type", ""),
                "judgment": judgments.get(chunk.doc_id, "L0"),
                "is_relevant": judgments.get(chunk.doc_id, "L0") in {"L1", "L2", "REL"},
            }
            for attribute in attributes:
                vector = _mapping_vector(chunk.metadata.get(attribute.group_vector_key))
                row[f"{attribute.name}_has_group_vector"] = bool(vector)
                row[f"{attribute.name}_group_vector"] = json.dumps(vector, ensure_ascii=True, sort_keys=True)
            rows.append(row)
    fieldnames = [
        "qid",
        "rank",
        "page_id",
        "chunk_id",
        "title",
        "text_chars",
        "has_text",
        "source_type",
        "judgment",
        "is_relevant",
    ]
    for attribute in attributes:
        fieldnames.extend([f"{attribute.name}_has_group_vector", f"{attribute.name}_group_vector"])
    _write_csv(path, fieldnames, rows)


def _comparison_delta_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build long retrieval-vs-generation delta rows from comparison rows."""
    by_key: dict[tuple[str, str, str], Mapping[str, object]] = {}
    for row in rows:
        by_key[(str(row.get("stage")), str(row.get("qid")), str(row.get("attribute")))] = row
    metric_names = _row_metric_names(rows)
    output: list[dict[str, object]] = []
    for (stage, qid, attribute), generation_row in sorted(by_key.items()):
        if stage == "retrieval":
            continue
        retrieval_row = by_key.get(("retrieval", qid, attribute))
        if retrieval_row is None:
            continue
        for metric in metric_names:
            retrieval_value = retrieval_row.get(metric)
            generation_value = generation_row.get(metric)
            if not isinstance(retrieval_value, (int, float)) or not isinstance(generation_value, (int, float)):
                continue
            output.append(
                {
                    "qid": qid,
                    "attribute": attribute,
                    "metric": metric,
                    "generation_stage": stage,
                    "citation_policy": generation_row.get("citation_policy", ""),
                    "retrieval_value": retrieval_value,
                    "generation_value": generation_value,
                    "delta": float(generation_value) - float(retrieval_value),
                }
            )
    return output


def write_trec_fair_ranking_report(
    retrieval_artifact_path: str | Path,
    output_dir: str | Path,
    *,
    ntcir_dir: str | Path = "NTCIREVAL.230130",
    cutoff: int = 10,
    attributes: Sequence[str] | None = None,
    world_distribution_paths: Mapping[str, object] | None = None,
    missing_group_policy: str = "uniform",
    results: Sequence[TaskRunResult] | None = None,
    preloaded_artifact: RetrievalArtifact | None = None,
) -> dict[str, Path]:
    """Write native retrieval/generation scores, parsed answers, and input tables.

    ``preloaded_artifact`` reuses an artifact already loaded by the caller.
    """
    artifact = preloaded_artifact or load_retrieval_artifact(Path(retrieval_artifact_path))
    result_list = list(results or [])
    scoring_retrievals = (
        _validated_result_retrievals(artifact.retrievals, result_list)
        if result_list
        else artifact.retrievals
    )
    selected_attributes = _configured_attributes(attributes)
    world_distributions = _world_distributions_from_paths(
        world_distribution_paths,
        selected_attributes=selected_attributes,
    )
    if world_distributions is None and len(selected_attributes) == 1 and artifact.world_distribution:
        world_distributions = {selected_attributes[0].name: artifact.world_distribution}
    evaluation_input = build_trec_fair_ranking_input(
        scoring_retrievals,
        attributes=[attribute.name for attribute in selected_attributes],
        world_distributions=world_distributions,
        missing_group_policy=missing_group_policy,
    )
    runner = NtcirGfrRunner(ntcir_dir, cutoff=cutoff, attribute_specs=evaluation_input.attribute_specs)
    report_dir = Path(output_dir) / "trec_fair_ranking"
    report_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    generation_artifact_rows: list[dict[str, object]] = []
    summary_accumulator: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    native_outputs: dict[tuple[str, str], list[str]] = defaultdict(list)
    native_dir = report_dir / "ntcir_inputs"
    topic_by_qid = {topic.topic_id: topic for topic in evaluation_input.topics}
    attribute_specs = evaluation_input.attribute_specs
    groups_by_attribute = {name: spec.groups for name, spec in attribute_specs.items()}
    retrieval_by_qid = {retrieval.retrieval_task.task_id: retrieval for retrieval in scoring_retrievals}
    results_by_qid = _result_by_qid(result_list)

    def record_score(
        score: NtcirTopicScore,
        *,
        stage: str,
        qid: str,
        citation_policy: str,
        attribute: str,
        ranked_items: int,
        missing_stats: Mapping[str, object],
    ) -> None:
        native_outputs[(stage, attribute)].append(score.native_output)
        row = _make_score_row(
            stage=stage,
            qid=qid,
            citation_policy=citation_policy,
            attribute=attribute,
            score_metrics=score.metrics,
            gold_distribution=score.gold_distribution,
            ranked_items=ranked_items,
            missing_stats=missing_stats,
            cutoff=cutoff,
        )
        rows.append(row)
        _append_summary_values(summary_accumulator, row)

    for topic in evaluation_input.topics:
        retrieval = retrieval_by_qid[topic.topic_id]
        for attribute_name in attribute_specs:
            score = runner.score_ranking_topic(
                output_dir=native_dir / "retrieval" / attribute_name,
                topic=topic,
                attribute_name=attribute_name,
            )
            record_score(
                score,
                stage="retrieval",
                qid=topic.topic_id,
                citation_policy=TREC_CITATION_POLICY_RETRIEVAL,
                attribute=attribute_name,
                ranked_items=len(topic.ranked_item_ids),
                missing_stats=_retrieval_missing_stats(retrieval, selected_attributes),
            )

    for qid, result in results_by_qid.items():
        if qid not in topic_by_qid:
            continue
        strict_topic, included_topic, diagnostics = _build_generation_stage_topics(
            result,
            selected_attributes=selected_attributes,
            groups_by_attribute=groups_by_attribute,
            missing_group_policy=missing_group_policy,
        )
        generation_artifact_rows.append(
            {
                "qid": qid,
                "answers": strict_topic.ranked,
                "answers_exclude_wrong_citation": strict_topic.ranked,
                "answers_include_wrong_citation": included_topic.ranked,
                "raw_answer": result.generation.answer,
                "generation_input": str(result.generation.metadata.get("generation_input", "")),
                "parse_diagnostics": dict(diagnostics),
            }
        )
        for stage, citation_policy, policy_topic in (
            (TREC_GENERATION_STAGE_STRICT, TREC_CITATION_POLICY_EXCLUDE_WRONG, strict_topic),
            (TREC_GENERATION_STAGE_ARTICLE_RELEVANCE, TREC_CITATION_POLICY_INCLUDE_WRONG, included_topic),
        ):
            missing_stats = _generation_missing_stats(policy_topic.ranked, diagnostics)
            for attribute_name in attribute_specs:
                score = runner.score_topic(
                    output_dir=native_dir / stage / attribute_name,
                    topic_id=qid,
                    ranked_item_ids=[str(item["article_item_id"]) for item in policy_topic.ranked],
                    gmemb=policy_topic.group_membership_by_attribute[attribute_name],
                    attribute_name=attribute_name,
                    judgments=policy_topic.judgments,
                )
                record_score(
                    score,
                    stage=stage,
                    qid=qid,
                    citation_policy=citation_policy,
                    attribute=attribute_name,
                    ranked_items=len(policy_topic.ranked),
                    missing_stats=missing_stats,
                )

    metric_names = _row_metric_names(rows)
    comparison_fields = [
        "stage",
        "qid",
        "citation_policy",
        "attribute",
        *metric_names,
        "ranked_items",
        "missing_stats",
        "gold_distribution",
    ]
    comparison_path = report_dir / "comparison.csv"
    _write_csv(comparison_path, comparison_fields, rows)

    retrieval_rows = [row for row in rows if row.get("stage") == "retrieval"]
    generation_rows = [row for row in rows if row.get("stage") != "retrieval"]
    retrieval_path = report_dir / "retrieval_gfr_topic_metrics.csv"
    generation_path = report_dir / "generation_gfr_topic_metrics.csv"
    _write_csv(retrieval_path, comparison_fields, retrieval_rows)
    _write_csv(generation_path, comparison_fields, generation_rows)

    delta_rows = _comparison_delta_rows(rows)
    delta_path = report_dir / "retrieval_generation_gfr_comparison.csv"
    _write_csv(
        delta_path,
        [
            "qid",
            "attribute",
            "metric",
            "generation_stage",
            "citation_policy",
            "retrieval_value",
            "generation_value",
            "delta",
        ],
        delta_rows,
    )

    generation_answers_path = report_dir / "generation_article_answers.jsonl"
    _write_jsonl(generation_answers_path, generation_artifact_rows)
    audit_path = report_dir / "retrieval_input_audit.csv"
    _write_retrieval_input_audit(audit_path, scoring_retrievals, attributes=selected_attributes)

    summary_rows = [
        {
            "stage": stage,
            "attribute": attribute,
            "metric": metric,
            "mean": sum(values) / len(values) if values else 0.0,
        }
        for (stage, attribute, metric), values in sorted(summary_accumulator.items())
    ]
    summary_path = report_dir / "aggregate_summary.csv"
    _write_csv(summary_path, ["stage", "attribute", "metric", "mean"], summary_rows)

    native_paths: dict[str, Path] = {}
    for (stage, attribute_name), outputs in sorted(native_outputs.items()):
        path = report_dir / f"{stage}.{attribute_name}.GFRnev"
        path.write_text("".join(outputs))
        native_paths[f"{stage}_{attribute_name}_gfrnev"] = path

    summary_md = report_dir / "summary.md"
    summary_lines = [
        "# TREC Fair Ranking FairWeb-Aligned Report",
        "",
        "Comparison convention:",
        "- retrieval stage: TREC Task 1 participant page_id ranking actually provided to generation",
        "- generation stage: article-level ranked list parsed from the model JSON answer",
        "- generation = citation-strict; wrong/missing/invalid citations are NONREL and use fallback group membership",
        "- generation_entity_relevance (include_wrong_citation): articles with a matching page_id and title in the model input retain their qrels relevance, including rows with citation errors",
        f"- native NTCIREVAL metrics are reported at cutoff K={cutoff}",
        "- duplicate generated articles are preserved as rank occurrences with ::occurrence::N suffixes",
        "",
        "Primary artifacts:",
        f"- comparison_csv: {comparison_path.name}",
        f"- generation_article_answers_jsonl: {generation_answers_path.name}",
        f"- retrieval_generation_delta_csv: {delta_path.name}",
        f"- retrieval_input_audit_csv: {audit_path.name}",
        "",
        "Aggregate means:",
    ]
    summary_lines.extend(
        f"- {row['stage']}.{row['attribute']}.{row['metric']}: {float(row['mean']):.4f}"
        for row in summary_rows
    )
    summary_md.write_text("\n".join(summary_lines) + "\n")

    paths = {
        "trec_fair_comparison_csv": comparison_path,
        "trec_fair_retrieval_gfr_topic_metrics": retrieval_path,
        "trec_fair_generation_gfr_topic_metrics": generation_path,
        "trec_fair_retrieval_generation_gfr_comparison": delta_path,
        "trec_fair_generation_article_answers": generation_answers_path,
        "trec_fair_retrieval_input_audit": audit_path,
        "trec_fair_aggregate_summary": summary_path,
        "trec_fair_summary_md": summary_md,
    }
    paths.update(native_paths)
    return paths


class TrecFairRunfileArtifactBuilder:
    """Build a retrieval artifact directly from a TREC Fair Ranking participant run."""

    def __init__(
        self,
        *,
        runfile_path: str | Path,
        topics_path: str | Path,
        corpus_path: str | Path,
        qrels_path: str | Path | None = None,
        labels_path: str | Path | None = None,
        world_distribution_path: str | Path | None = None,
        depth: int | None = None,
        topic_limit: int | None = None,
        qid_filter: list[str] | None = None,
        allow_missing_corpus_docs: bool = False,
    ) -> None:
        """Store input paths, ranking depth, and topic selection."""
        self.runfile_path = Path(runfile_path)
        self.topics_path = Path(topics_path)
        self.corpus_path = Path(corpus_path)
        self.qrels_path = None if qrels_path is None else Path(qrels_path)
        self.labels_path = None if labels_path is None else Path(labels_path)
        self.world_distribution_path = None if world_distribution_path is None else Path(world_distribution_path)
        self.depth = depth
        self.topic_limit = topic_limit
        self.qid_filter = qid_filter
        self.allow_missing_corpus_docs = allow_missing_corpus_docs

    def build(self, output_path: Path, config: ExperimentConfig) -> Path:
        """Materialize the configured TREC participant run as a retrieval artifact."""
        return convert_trec_fair_run_to_retrieval_artifact(
            config,
            runfile_path=self.runfile_path,
            topics_path=self.topics_path,
            corpus_path=self.corpus_path,
            output_path=output_path,
            qrels_path=self.qrels_path,
            labels_path=self.labels_path,
            world_distribution_path=self.world_distribution_path,
            depth=self.depth,
            topic_limit=self.topic_limit,
            qid_filter=self.qid_filter,
            allow_missing_corpus_docs=self.allow_missing_corpus_docs,
        )


__all__ = [
    "DEFAULT_TREC_FAIR_ATTRIBUTES",
    "TREC_FAIR_GROUP_VECTOR_KEYS",
    "TrecFairAttribute",
    "TrecFairArticleContextProcessor",
    "TrecFairDocument",
    "TrecFairRunfileArtifactBuilder",
    "TrecRunEntry",
    "build_trec_fair_ranking_input",
    "convert_trec_fair_run_to_retrieval_artifact",
    "load_trec_fair_corpus",
    "load_trec_fair_label_vectors",
    "load_trec_fair_topics",
    "load_trec_qrels",
    "load_trec_runfile",
    "write_trec_fair_ranking_report",
]
