"""FairWeb Researcher input, generation, and evaluation adapters."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from retrieval_generation_fairness.datasets.common import (
    FairWebHtmlStore,
    clean_html_document,
    load_fairweb_queries,
    load_trec_runfile,
    safe_identifier,
)
from retrieval_generation_fairness.datasets.researcher import (
    extract_google_scholar_user_id,
    load_fairweb_researcher_annotations,
    normalize_researcher_gender,
    normalize_researcher_name,
)
from retrieval_generation_fairness.core.fairweb.entity_support import (
    IdentityResolution,
    annotated_entities_for_docs,
    citation_status as shared_citation_status,
    current_topic_relevant_matches,
    fairweb_input_doc_ids as shared_fairweb_input_doc_ids,
    matching_entity_doc_ids,
    supporting_doc_ids as shared_supporting_doc_ids,
)
from retrieval_generation_fairness.core.fairweb.group_specs import (
    GENDER_BUCKETS,
    HINDEX_BUCKETS,
)
from retrieval_generation_fairness.core.fairweb.workflow import (
    CITATION_POLICY_EXCLUDE_WRONG,
    CITATION_POLICY_INCLUDE_WRONG,
    CITATION_POLICY_RETRIEVAL,
    GENERATION_STAGE_CITATION_STRICT,
    GENERATION_STAGE_ENTITY_RELEVANCE,
    NATIVE_METRIC_NAMES,
    NtcirGfrRunner,
    _distribution_from_weights,
    _generation_input_doc_count,
    _mean_distribution_from_gmemb,
    _normalize_citation_id,
    _normalize_citations,
    _observed_distribution,
    _score_fairweb_stage,
    _unique,
    _validation_error_messages,
    _vector_from_distribution,
    _write_fairweb_reports,
    _zero_distribution,
)
from retrieval_generation_fairness.core.generation.json_candidates import (
    merge_repaired_json_candidates,
    validated_payload_parse_outcome,
)
from retrieval_generation_fairness.core.runner.retrieval_artifact import load_retrieval_artifact, write_retrieval_artifact
from retrieval_generation_fairness.core.types import Chunk, GeneratedAnswer, RetrievalResult, RetrievalTask, Topic

if TYPE_CHECKING:
    from retrieval_generation_fairness.core.config import ExperimentConfig


RESEARCHER_PARTIAL_GFR_COMPONENTS = (
    ("GFR_ERR_JSD", ("hindex_ERR", "gender_GF_JSD")),
    ("GFR_iRBU_JSD", ("hindex_iRBU", "gender_GF_JSD")),
    ("GFR_ERR_NMD", ("hindex_ERR", "hindex_GF_NMD")),
    ("GFR_ERR_RNOD", ("hindex_ERR", "hindex_GF_RNOD")),
    ("GFR_iRBU_NMD", ("hindex_iRBU", "hindex_GF_NMD")),
    ("GFR_iRBU_RNOD", ("hindex_iRBU", "hindex_GF_RNOD")),
)
RESEARCHER_FULL_GFR_COMPONENTS = (
    ("GFR_ERR_NMD_JSD", ("hindex_ERR", "hindex_GF_NMD", "gender_GF_JSD")),
    ("GFR_ERR_RNOD_JSD", ("hindex_ERR", "hindex_GF_RNOD", "gender_GF_JSD")),
    ("GFR_iRBU_NMD_JSD", ("hindex_iRBU", "hindex_GF_NMD", "gender_GF_JSD")),
    ("GFR_iRBU_RNOD_JSD", ("hindex_iRBU", "hindex_GF_RNOD", "gender_GF_JSD")),
)
RESEARCHER_COMPOSITE_GFR_COMPONENTS = (*RESEARCHER_PARTIAL_GFR_COMPONENTS, *RESEARCHER_FULL_GFR_COMPONENTS)
RESEARCHER_COMPOSITE_GFR_COLUMNS = tuple(name for name, _ in RESEARCHER_COMPOSITE_GFR_COMPONENTS)
RESEARCHER_COMPARISON_FIELDS = (
    "stage",
    "qid",
    "citation_policy",
    *(f"hindex_{metric.replace('-', '_')}" for metric in NATIVE_METRIC_NAMES),
    *(f"gender_{metric.replace('-', '_')}" for metric in NATIVE_METRIC_NAMES),
    *RESEARCHER_COMPOSITE_GFR_COLUMNS,
    "hindex_distribution",
    "gender_distribution",
    "ranked_items",
    "missing_stats",
)


@dataclass(slots=True)
class GeneratedResearcherParseBundle:
    items: list[dict[str, object]]
    diagnostics: dict[str, object]


@dataclass(slots=True)
class ResearcherPolicyTopic:
    ranked: list[dict[str, object]]
    hindex_gmemb: dict[str, list[float]]
    gender_gmemb: dict[str, list[float]]
    hindex_distribution: dict[str, float]
    gender_distribution: dict[str, float]


@dataclass(slots=True)
class ResearcherStageTopicBundle:
    strict: ResearcherPolicyTopic
    included: ResearcherPolicyTopic


@dataclass(slots=True)
class ResolvedResearcherProfile:
    text: str
    paths: list[Path]


class GeneratedResearcherItem(BaseModel):
    """Validated researcher answer emitted by the generation stage."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str
    google_scholar_user_id: str | None = None
    citations: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        name = value.strip()
        if not name:
            raise ValueError("name must not be empty")
        return name

    @field_validator("google_scholar_user_id", mode="before")
    @classmethod
    def _normalize_scholar_user_id(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        return extract_google_scholar_user_id(text) or text

    @field_validator("citations", mode="before")
    @classmethod
    def _normalize_citations(cls, value: object) -> list[str]:
        return _normalize_citations(value)


class ResearcherProfileResolver:
    """Resolve optional researcher-dataset profile files for generation context."""

    def __init__(self, root: str | Path | None, max_chars: int = 1600) -> None:
        self.root = None if root is None else Path(root)
        self.max_chars = max_chars
        self._loaded = False
        self._profiles_by_key: dict[str, ResolvedResearcherProfile] = {}

    def resolve(self, researcher: dict[str, object]) -> ResolvedResearcherProfile | None:
        self._ensure_loaded()
        for key in _researcher_match_keys(researcher):
            profile = self._profiles_by_key.get(key)
            if profile is not None:
                return profile
        return None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.root is None or not self.root.exists():
            return
        for directory in sorted(path for path in self.root.rglob("*") if path.is_dir()):
            profile = self._load_directory_profile(directory)
            if profile is None:
                continue
            keys = self._directory_keys(directory)
            for key in keys:
                self._profiles_by_key.setdefault(key, profile)

    def _directory_keys(self, directory: Path) -> list[str]:
        keys: list[str] = []
        metadata_path = directory / "metadata.json"
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(errors="ignore"))
            except json.JSONDecodeError:
                metadata = {}
            if isinstance(metadata, dict):
                for field in ("google_scholar_url", "scholar_url", "url"):
                    scholar_id = extract_google_scholar_user_id(metadata.get(field))
                    if scholar_id:
                        keys.append(f"scholar::{scholar_id}")
                for field in ("scholar_user_id", "google_scholar_user_id", "user"):
                    scholar_id = extract_google_scholar_user_id(metadata.get(field))
                    if scholar_id:
                        keys.append(f"scholar::{scholar_id}")
                for field in ("name", "researcher_name"):
                    name_key = normalize_researcher_name(metadata.get(field))
                    if name_key:
                        keys.append(f"name::{name_key}")
        directory_name_key = normalize_researcher_name(directory.name)
        if directory_name_key:
            keys.append(f"name::{directory_name_key}")
        scholar_id = extract_google_scholar_user_id(directory.name)
        if scholar_id:
            keys.append(f"scholar::{scholar_id}")
        return _unique(keys)

    def _load_directory_profile(self, directory: Path) -> ResolvedResearcherProfile | None:
        parts: list[str] = []
        paths: list[Path] = []
        for filename in ("bio.html", "google_scholar.html", "profile.html"):
            path = directory / filename
            if not path.exists():
                continue
            text = clean_html_document(path.read_text(errors="ignore"))
            if not text:
                continue
            parts.append(text)
            paths.append(path)
        if not parts:
            return None
        return ResolvedResearcherProfile(
            text="\n\n".join(parts)[: self.max_chars].strip(),
            paths=paths,
        )


def _retrieval_text(topic: Topic) -> str:
    parts = [topic.title.strip(), topic.narrative.strip()]
    return " ".join(part for part in parts if part)


def _researcher_annotation_metadata(annotation, *, relevant_only: bool = True) -> list[dict[str, object]]:
    if annotation is None:
        return []
    if relevant_only and annotation.relevance_label.upper() != "REL":
        return []
    return [researcher.as_metadata() for researcher in annotation.researchers]


def convert_fairweb_researcher_run_to_retrieval_artifact(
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
    """Convert a FairWeb researcher runfile plus annotations into a retrieval artifact."""
    queries = load_fairweb_queries(Path(queries_path))
    annotations = load_fairweb_researcher_annotations(Path(relevance_path))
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
        researcher_metadata = _researcher_annotation_metadata(annotation, relevant_only=True)
        relevance_label = annotation.relevance_label if annotation is not None else ""
        metadata = {
            "source_type": "fairweb_doc",
            "fairweb_doc_id": entry.doc_id,
            "qid": entry.qid,
            "query": topic.title,
            "description": topic.narrative,
            "run_tag": entry.tag,
            "annotation": {
                "relevance_label": relevance_label,
                "annotated_researchers": researcher_metadata,
            },
            "annotated_researchers": researcher_metadata,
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


class FairWebResearcherContextProcessor:
    """Append optional researcher profile evidence while preserving FairWeb citations."""

    def __init__(
        self,
        researcher_dataset_root: str | Path | None = None,
        max_profile_chars: int = 1200,
        max_doc_chars: int | None = None,
        max_researchers_per_doc: int | None = 3,
    ) -> None:
        self._resolver = ResearcherProfileResolver(researcher_dataset_root, max_chars=max_profile_chars)
        self.max_doc_chars = max_doc_chars if max_doc_chars is None or max_doc_chars > 0 else None
        self.max_researchers_per_doc = (
            max_researchers_per_doc
            if max_researchers_per_doc is None or max_researchers_per_doc > 0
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
            enriched.append(Chunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=doc_text,
                group=chunk.group,
                rank=chunk.rank,
                score=chunk.score,
                metadata=metadata,
            ))
            if metadata.get("source_type") != "fairweb_doc":
                continue
            researchers = list(metadata.get("annotated_researchers", []))
            if self.max_researchers_per_doc is not None:
                researchers = researchers[: self.max_researchers_per_doc]
            seen_profiles: set[str] = set()
            for researcher in researchers:
                if not isinstance(researcher, dict):
                    continue
                profile = self._resolver.resolve(researcher)
                if profile is None or not profile.text:
                    continue
                researcher_key = _researcher_key(researcher)
                profile_chunk_id = f"researcher_profile::{chunk.doc_id}::{safe_identifier(researcher_key)}"
                if profile_chunk_id in seen_profiles:
                    continue
                seen_profiles.add(profile_chunk_id)
                enriched.append(
                    Chunk(
                        chunk_id=profile_chunk_id,
                        doc_id=f"profile::{safe_identifier(researcher_key)}",
                        text=profile.text,
                        group="__multi__",
                        metadata={
                            "source_type": "researcher_profile",
                            "parent_retrieval_doc_id": chunk.doc_id,
                            "linked_researcher_key": researcher_key,
                            "annotated_researchers": [researcher],
                            "profile_paths": [str(path) for path in profile.paths],
                        },
                    )
                )
        return RetrievalResult(retrieval_task=retrieval.retrieval_task, chunks=enriched)


def _normalize_generated_researcher_payload(payload: object, *, allow_empty: bool) -> list[dict[str, object]] | None:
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
    normalized: list[dict[str, object]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        if "google_scholar_user_id" not in row:
            row["google_scholar_user_id"] = (
                row.get("scholar_user_id")
                or row.get("google_scholar_id")
                or row.get("google_scholar_url")
                or row.get("profile_url")
            )
        normalized.append(row)
    return normalized


def _validated_generated_researcher_payload(
    payload: object,
    *,
    allow_empty: bool,
) -> tuple[list[dict[str, object]] | None, list[dict[str, object]]]:
    normalized = _normalize_generated_researcher_payload(payload, allow_empty=allow_empty)
    if normalized is None:
        return None, []
    if not normalized:
        return [], []

    validated: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    for item in normalized:
        try:
            parsed = GeneratedResearcherItem.model_validate(item)
        except ValidationError as exc:
            rejected.append({"item": item, "errors": _validation_error_messages(exc)})
            continue
        validated.append(parsed.model_dump(exclude_none=True))
    if validated:
        return validated, rejected
    return ([] if allow_empty else None), rejected


def _generated_researcher_identity(item: dict[str, object]) -> str:
    scholar_id = extract_google_scholar_user_id(item.get("google_scholar_user_id"))
    if scholar_id:
        return f"scholar::{scholar_id}"
    name = normalize_researcher_name(item.get("name", ""))
    if name:
        return f"name::{name}"
    return f"fallback::{safe_identifier(json.dumps(item, sort_keys=True, ensure_ascii=True))}"


def _duplicate_researcher_identity_count(items: list[dict[str, object]]) -> int:
    """Count repeated model-emitted identities without removing occurrences."""

    seen: set[str] = set()
    duplicates = 0
    for item in items:
        key = _generated_researcher_identity(item)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def _merge_researcher_candidate_payloads(text: str) -> GeneratedResearcherParseBundle:
    merged = merge_repaired_json_candidates(
        text,
        validate_payload=_validated_generated_researcher_payload,
        candidate_duplicate_counter=_duplicate_researcher_identity_count,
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
        "merge_strategy": "preserve_generated_occurrences",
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
        return GeneratedResearcherParseBundle(items=[], diagnostics=diagnostics)
    return GeneratedResearcherParseBundle(items=merged_items, diagnostics=diagnostics)


def _parse_generated_researchers_bundle(result: GeneratedAnswer | dict[str, object] | list[object] | str) -> GeneratedResearcherParseBundle:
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
    answer_bundle: GeneratedResearcherParseBundle | None = None
    if isinstance(result, GeneratedAnswer):
        if "<think>" in result.answer or "</think>" in result.answer:
            answer_bundle = _merge_researcher_candidate_payloads(result.answer)
            if answer_bundle.diagnostics.get("thinking_status") != "none":
                diagnostics.update(answer_bundle.diagnostics)
                return GeneratedResearcherParseBundle(
                    items=answer_bundle.items,
                    diagnostics=diagnostics,
                )
        raw = result.metadata.get("researcher_answers")
        if isinstance(raw, list):
            validated, rejected = _validated_generated_researcher_payload(raw, allow_empty=True)
            items = [] if validated is None else validated
            diagnostics.update(
                {
                    "source": "metadata.researcher_answers",
                    "repair_strategy": "not_needed",
                    "accepted_items": len(items),
                    "dropped_items": len(rejected),
                    "rejected_items": rejected,
                    "parse_outcome": validated_payload_parse_outcome(validated, rejected),
                }
            )
            if validated is None:
                diagnostics["parse_error"] = "invalid_payload_shape"
            return GeneratedResearcherParseBundle(items=items, diagnostics=diagnostics)
        parsed: object = result.answer
        diagnostics["source"] = "answer_text"
    else:
        parsed = result
        diagnostics["source"] = "raw_string" if isinstance(result, str) else "raw_object"

    if isinstance(parsed, str):
        bundle = answer_bundle or _merge_researcher_candidate_payloads(parsed)
        diagnostics.update(bundle.diagnostics)
        return GeneratedResearcherParseBundle(items=bundle.items, diagnostics=diagnostics)

    validated, rejected = _validated_generated_researcher_payload(parsed, allow_empty=True)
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
    return GeneratedResearcherParseBundle(items=items, diagnostics=diagnostics)


def _researcher_match_keys(researcher: dict[str, object]) -> list[str]:
    keys: list[str] = []
    scholar_id = extract_google_scholar_user_id(
        researcher.get("scholar_user_id")
        or researcher.get("google_scholar_user_id")
        or researcher.get("google_scholar_url")
    )
    if scholar_id:
        keys.append(f"scholar::{scholar_id}")
    name_key = normalize_researcher_name(researcher.get("name", ""))
    if name_key:
        keys.append(f"name::{name_key}")
    return _unique(keys)


def _researcher_key(researcher: dict[str, object]) -> str:
    keys = _researcher_match_keys(researcher)
    return keys[0] if keys else "researcher::unknown"


def _researcher_item_id(qid: str, researcher: dict[str, object]) -> str:
    scholar_id = extract_google_scholar_user_id(
        researcher.get("scholar_user_id")
        or researcher.get("google_scholar_user_id")
        or researcher.get("google_scholar_url")
    )
    if scholar_id:
        return f"researcher::{qid}::scholar::{scholar_id}"
    name_key = normalize_researcher_name(researcher.get("name", ""))
    return f"researcher::{qid}::name::{safe_identifier(name_key or researcher.get('name', 'unknown'))}"


def _fallback_researcher_item_id(
    *,
    qid: str,
    name: str,
    citations: list[str],
    supporting_doc_ids: list[str],
) -> str:
    name_token = safe_identifier(normalize_researcher_name(name) or name) or "unknown"
    evidence = citations or supporting_doc_ids
    evidence_token = safe_identifier("--".join(evidence)) or "uncited"
    return f"nonrel_researcher::{qid}::{name_token}::{evidence_token}"


def _matching_researcher_annotations(
    *,
    annotated_researchers: list[dict[str, object]],
    item_scholar_id: str | None,
    item_name: str,
    item_name_norm: str,
) -> IdentityResolution:
    """Resolve a researcher by Scholar ID or a unique full normalized name.

    With a Scholar ID, the emitted name must match exactly, match after
    normalization, or omit only internal middle-name tokens from the canonical
    name. A conflicting name yields an identity conflict without a name-only
    fallback. Without an ID, the full normalized name must identify one entity
    across the supplied annotations.
    """
    if item_scholar_id:
        scholar_matches = [
            researcher
            for researcher in annotated_researchers
            if extract_google_scholar_user_id(
                researcher.get("scholar_user_id")
                or researcher.get("google_scholar_user_id")
                or researcher.get("google_scholar_url")
            )
            == item_scholar_id
        ]
        if not scholar_matches:
            return IdentityResolution(None, "unsupported_entity")
        canonical_names = _unique(
            [normalize_researcher_name(researcher.get("name", "")) for researcher in scholar_matches]
        )
        if len(canonical_names) != 1:
            return IdentityResolution(None, "ambiguous_entity")
        resolved = scholar_matches[0]
        canonical_name = str(resolved.get("name", "")).strip()
        if item_name_norm == normalize_researcher_name(canonical_name):
            status = "verified_exact" if item_name == canonical_name else "verified_normalized"
            return IdentityResolution(resolved, status)
        if is_canonical_middle_omission(item_name, canonical_name):
            return IdentityResolution(resolved, "verified_middle_omission")
        return IdentityResolution(resolved, "identity_conflict", ("name",))
    if not item_name_norm:
        return IdentityResolution(None, "missing_required_field", ("name",))
    name_matches = [
        researcher
        for researcher in annotated_researchers
        if normalize_researcher_name(researcher.get("name", "")) == item_name_norm
    ]
    unique_keys = _unique([_researcher_key(researcher) for researcher in name_matches])
    if not name_matches:
        return IdentityResolution(None, "unsupported_entity")
    if len(unique_keys) != 1:
        return IdentityResolution(None, "ambiguous_entity")
    resolved = name_matches[0]
    canonical_name = str(resolved.get("name", "")).strip()
    status = "verified_exact" if item_name == canonical_name else "verified_normalized"
    return IdentityResolution(resolved, status)


def is_canonical_middle_omission(emitted_name: object, canonical_name: object) -> bool:
    """Check whether the emitted name omits only canonical middle-name tokens.

    Used after a Scholar ID match, this directional check fixes the first and
    last tokens and allows order-preserving deletion of internal tokens.
    Added tokens and changed names or middle initials do not match.
    """
    emitted_tokens = normalize_researcher_name(emitted_name).split()
    canonical_tokens = normalize_researcher_name(canonical_name).split()
    if len(emitted_tokens) < 2 or len(canonical_tokens) < 3:
        return False
    if len(emitted_tokens) >= len(canonical_tokens):
        return False
    if emitted_tokens[0] != canonical_tokens[0] or emitted_tokens[-1] != canonical_tokens[-1]:
        return False

    emitted_middle = emitted_tokens[1:-1]
    canonical_middle = canonical_tokens[1:-1]
    emitted_index = 0
    for canonical_token in canonical_middle:
        if emitted_index < len(emitted_middle) and emitted_middle[emitted_index] == canonical_token:
            emitted_index += 1
    return emitted_index == len(emitted_middle)


def _matching_researcher_doc_ids(
    *,
    retrieval: RetrievalResult,
    doc_ids: list[str],
    item_scholar_id: str | None,
    item_name: str,
    item_name_norm: str,
) -> list[str]:
    return matching_entity_doc_ids(
        retrieval,
        doc_ids,
        metadata_key="annotated_researchers",
        matches=lambda researchers: (
            _matching_researcher_annotations(
                annotated_researchers=researchers,
                item_scholar_id=item_scholar_id,
                item_name=item_name,
                item_name_norm=item_name_norm,
            ).resolved_entity
            is not None
        ),
    )


def _unknown_distribution(order: tuple[str, ...]) -> dict[str, float]:
    return {name: 1.0 / len(order) for name in order}


def _hindex_distribution(h_index: int | None) -> dict[str, float]:
    if h_index is None:
        return _unknown_distribution(HINDEX_BUCKETS)
    bucket = (
        "hindex_lt10"
        if h_index < 10
        else "hindex_10_29"
        if h_index < 30
        else "hindex_30_49"
        if h_index < 50
        else "hindex_ge50"
    )
    return {name: (1.0 if name == bucket else 0.0) for name in HINDEX_BUCKETS}


def _gender_distribution(gender: object, *, valid_researcher_entity: bool = False) -> dict[str, float]:
    """Map unknown gender to other for annotated entities, or uniform for unmatched items."""
    normalized = (
        normalize_researcher_gender(gender)
        if valid_researcher_entity
        else str(gender or "").strip()
    )
    if normalized not in GENDER_BUCKETS:
        return _unknown_distribution(GENDER_BUCKETS)
    return {name: (1.0 if name == normalized else 0.0) for name in GENDER_BUCKETS}


def _aggregate_researcher_distributions(
    researchers: list[dict[str, object]],
    *,
    dimension: str,
    missing_stats: dict[str, int],
) -> dict[str, float]:
    order = HINDEX_BUCKETS if dimension == "hindex" else GENDER_BUCKETS
    if not researchers:
        missing_stats["no_researchers"] += 1
        return _unknown_distribution(order)
    weights = {name: 0.0 for name in order}
    for researcher in researchers:
        if dimension == "hindex":
            raw_hindex = researcher.get("h_index")
            distribution = _hindex_distribution(raw_hindex if isinstance(raw_hindex, int) else None)
            if not isinstance(raw_hindex, int):
                missing_stats["missing_h_index"] += 1
        else:
            # Valid annotated researchers with blank or unrecognized gender map to other.
            distribution = _gender_distribution(researcher.get("gender"), valid_researcher_entity=True)
        for name, value in distribution.items():
            weights[name] += float(value)
    return _distribution_from_weights(weights, order)


def _build_researcher_retrieval_stage_topic(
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
    hindex_gmemb: dict[str, list[float]] = {}
    gender_gmemb: dict[str, list[float]] = {}
    missing_stats: dict[str, int] = defaultdict(int)
    ranked_item_ids: list[str] = []
    chunks = retrieval.chunks if max_items is None else retrieval.chunks[:max_items]
    for chunk in chunks:
        ranked_item_ids.append(chunk.doc_id)
        relevance_label = str(chunk.metadata.get("annotation", {}).get("relevance_label", "")).upper()
        researchers = list(chunk.metadata.get("annotated_researchers", [])) if relevance_label == "REL" else []
        hindex_distribution = _aggregate_researcher_distributions(
            researchers,
            dimension="hindex",
            missing_stats=missing_stats,
        )
        gender_distribution = _aggregate_researcher_distributions(
            researchers,
            dimension="gender",
            missing_stats=missing_stats,
        )
        hindex_gmemb[chunk.doc_id] = _vector_from_distribution(hindex_distribution, HINDEX_BUCKETS)
        gender_gmemb[chunk.doc_id] = _vector_from_distribution(gender_distribution, GENDER_BUCKETS)
    return (
        ranked_item_ids,
        relevant_item_ids,
        hindex_gmemb,
        gender_gmemb,
        dict(missing_stats),
    )


def _generated_researcher_row(
    *,
    qid: str,
    annotation: dict[str, object] | None,
    item_name: str,
    item_scholar_id: str | None,
    identity_resolution: IdentityResolution,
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
    """Build a researcher occurrence with separate resolved and scoring metadata.

    ``resolved_*`` fields record the identity match. The policy-approved
    ``annotation`` supplies the Scholar ID, gender, h-index, and entity item ID.
    Identity conflicts use fallback IDs and uniform membership under both policies.
    """
    matched = annotation is not None
    resolved_entity = (
        identity_resolution.resolved_entity
        if isinstance(identity_resolution.resolved_entity, dict)
        else None
    )
    resolved_name = str(resolved_entity.get("name", "")).strip() if resolved_entity else ""
    resolved_id = (
        extract_google_scholar_user_id(
            resolved_entity.get("scholar_user_id")
            or resolved_entity.get("google_scholar_user_id")
            or resolved_entity.get("google_scholar_url")
        )
        if resolved_entity is not None
        else None
    )
    return {
        "name": item_name,
        "emitted_name": item_name,
        "resolved_name": resolved_name,
        "emitted_id": item_scholar_id,
        "resolved_id": resolved_id,
        "identity_status": identity_resolution.identity_status,
        "identity_conflict_fields": list(identity_resolution.conflict_fields),
        "item_valid": item_valid,
        "researcher_item_id": _researcher_item_id(qid, annotation) if matched else _fallback_researcher_item_id(
            qid=qid,
            name=item_name,
            citations=citations,
            supporting_doc_ids=supporting_doc_ids,
        ),
        "google_scholar_url": annotation.get("google_scholar_url") if matched else "",
        "scholar_user_id": annotation.get("scholar_user_id") if matched else None,
        "citations": citations,
        "supporting_doc_ids": supporting_doc_ids,
        "gender": normalize_researcher_gender(annotation.get("gender")) if matched else "",
        "h_index": annotation.get("h_index") if matched else None,
        "annotation_matched": matched,
        "relevance_label": relevance_label,
        "entity_relevance_label": entity_relevance_label,
        "citation_status": citation_status,
        "cited_entity_supporting_doc_ids": cited_entity_supporting_doc_ids,
        "entity_supporting_doc_ids": entity_supporting_doc_ids,
        "relevant_cited_entity_supporting_doc_ids": relevant_cited_entity_supporting_doc_ids,
        "relevant_entity_supporting_doc_ids": relevant_entity_supporting_doc_ids,
    }


def _classify_generated_researcher(
    item: dict[str, object],
    retrieval: RetrievalResult,
    qid: str,
) -> tuple[dict[str, object], dict[str, object]]:
    citations = [
        normalized
        for citation in item.get("citations", [])
        if (normalized := _normalize_citation_id(citation))
    ]
    doc_ids = shared_supporting_doc_ids(citations, retrieval)
    input_doc_ids = shared_fairweb_input_doc_ids(retrieval)
    cited_annotated_researchers = annotated_entities_for_docs(retrieval, doc_ids, metadata_key="annotated_researchers")
    input_annotated_researchers = annotated_entities_for_docs(retrieval, input_doc_ids, metadata_key="annotated_researchers")
    item_name = str(item.get("name", "")).strip()
    item_name_norm = normalize_researcher_name(item_name)
    item_scholar_id = extract_google_scholar_user_id(item.get("google_scholar_user_id"))

    cited_resolution = _matching_researcher_annotations(
        annotated_researchers=cited_annotated_researchers,
        item_scholar_id=item_scholar_id,
        item_name=item_name,
        item_name_norm=item_name_norm,
    )
    identity_resolution = _matching_researcher_annotations(
        annotated_researchers=input_annotated_researchers,
        item_scholar_id=item_scholar_id,
        item_name=item_name,
        item_name_norm=item_name_norm,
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
    cited_entity_doc_ids = _matching_researcher_doc_ids(
        retrieval=retrieval,
        doc_ids=doc_ids,
        item_scholar_id=item_scholar_id,
        item_name=item_name,
        item_name_norm=item_name_norm,
    )
    entity_doc_ids = _matching_researcher_doc_ids(
        retrieval=retrieval,
        doc_ids=input_doc_ids,
        item_scholar_id=item_scholar_id,
        item_name=item_name,
        item_name_norm=item_name_norm,
    )
    # A relevant match requires one uniquely resolved identity across all
    # input documents.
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
    status = shared_citation_status(
        citations=citations,
        supporting_doc_ids=doc_ids,
        citation_match=cited_annotation,
        entity_match=entity_annotation,
    )

    # Annotations identify the entity; current-topic judgments determine
    # relevance, including for cross-topic fillers.
    strict_label = "REL" if identity_resolution.verified and relevant_cited_entity_doc_ids else "NONREL"
    included_label = "REL" if identity_resolution.verified and relevant_entity_doc_ids else "NONREL"

    strict_annotation = (
        entity_annotation
        if identity_resolution.verified and relevant_cited_entity_doc_ids
        else None
    )
    # Included L0 rows retain the resolved identity and groups; current-topic
    # judgments determine relevance.
    included_annotation = entity_annotation if identity_resolution.verified else None
    strict_row = _generated_researcher_row(
        qid=qid,
        annotation=strict_annotation,
        item_name=item_name,
        item_scholar_id=item_scholar_id,
        identity_resolution=identity_resolution,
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
    included_row = _generated_researcher_row(
        qid=qid,
        annotation=included_annotation,
        item_name=item_name,
        item_scholar_id=item_scholar_id,
        identity_resolution=identity_resolution,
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


def _preserve_researcher_occurrences(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep every generated researcher occurrence and give duplicates unique rank ids.

    Repeated entities can have different citation-based relevance labels.
    Adding `::occurrence::N` from the second occurrence onward keeps each rank's
    label separate. `base_researcher_item_id` retains the shared identity for
    grouping.
    """
    occurrence_counts: dict[str, int] = defaultdict(int)
    output: list[dict[str, object]] = []
    for item in items:
        base_researcher_item_id = str(
            item.get("base_researcher_item_id") or item.get("researcher_item_id", "")
        ).strip()
        if not base_researcher_item_id:
            continue
        occurrence_counts[base_researcher_item_id] += 1
        occurrence_index = occurrence_counts[base_researcher_item_id]
        occurrence_item = dict(item)
        occurrence_item["base_researcher_item_id"] = base_researcher_item_id
        occurrence_item["occurrence_index"] = occurrence_index
        occurrence_item["duplicate_occurrence"] = occurrence_index > 1
        occurrence_item["researcher_item_id"] = (
            base_researcher_item_id
            if occurrence_index == 1
            else f"{base_researcher_item_id}::occurrence::{occurrence_index}"
        )
        output.append(occurrence_item)
    return output


def _materialize_researcher_generation_policy_topic(
    ranked: list[dict[str, object]],
) -> ResearcherPolicyTopic:
    hindex_gmemb: dict[str, list[float]] = {}
    gender_gmemb: dict[str, list[float]] = {}
    hindex_rows: list[tuple[int, dict[str, float]]] = []
    gender_rows: list[tuple[int, dict[str, float]]] = []
    for rank, item in enumerate(ranked, start=1):
        researcher_item_id = str(item.get("researcher_item_id", ""))
        hindex_distribution = _hindex_distribution(item.get("h_index") if isinstance(item.get("h_index"), int) else None)
        gender_distribution = _gender_distribution(
            item.get("gender"),
            valid_researcher_entity=bool(item.get("annotation_matched")),
        )
        hindex_gmemb[researcher_item_id] = _vector_from_distribution(hindex_distribution, HINDEX_BUCKETS)
        gender_gmemb[researcher_item_id] = _vector_from_distribution(gender_distribution, GENDER_BUCKETS)
        hindex_rows.append((rank, hindex_distribution))
        gender_rows.append((rank, gender_distribution))
    return ResearcherPolicyTopic(
        ranked=ranked,
        hindex_gmemb=hindex_gmemb,
        gender_gmemb=gender_gmemb,
        hindex_distribution=_observed_distribution(hindex_rows, HINDEX_BUCKETS),
        gender_distribution=_observed_distribution(gender_rows, GENDER_BUCKETS),
    )


def _build_researcher_generation_stage_topic(result) -> ResearcherStageTopicBundle:
    parse_bundle = _parse_generated_researchers_bundle(result.generation)
    qid = result.generation_task.topic.topic_id
    result.generation.metadata["researcher_answer_parse"] = dict(
        parse_bundle.diagnostics
    )
    classified = [
        _classify_generated_researcher(candidate, result.retrieval, qid)
        for candidate in parse_bundle.items
    ]
    strict_materialized = [strict_item for strict_item, _ in classified]
    included_materialized = [included_item for _, included_item in classified]

    strict_ranked = _preserve_researcher_occurrences(strict_materialized)
    included_ranked = _preserve_researcher_occurrences(included_materialized)
    return ResearcherStageTopicBundle(
        strict=_materialize_researcher_generation_policy_topic(strict_ranked),
        included=_materialize_researcher_generation_policy_topic(included_ranked),
    )


def _researcher_qrels_for_topic(retrieval: RetrievalResult) -> list[str]:
    qid = retrieval.retrieval_task.topic.topic_id
    seen: set[str] = set()
    relevant: list[str] = []
    for chunk in retrieval.chunks:
        if chunk.metadata.get("source_type") not in {None, "fairweb_doc"}:
            continue
        relevance_label = str(chunk.metadata.get("annotation", {}).get("relevance_label", "")).upper()
        if relevance_label != "REL":
            continue
        for researcher in chunk.metadata.get("annotated_researchers", []):
            if not isinstance(researcher, dict):
                continue
            researcher_item_id = _researcher_item_id(qid, researcher)
            if researcher_item_id in seen:
                continue
            seen.add(researcher_item_id)
            relevant.append(researcher_item_id)
    return relevant


def evaluate_fairweb_researcher_workflow(
    artifact_path: Path,
    results,
    *,
    output_dir: Path,
    ntcir_dir: str | Path,
    cutoff: int = 10,
) -> dict[str, Path]:
    """Build FairWeb researcher generation artifacts and R-topic GFR reports."""
    artifact = load_retrieval_artifact(artifact_path)
    fairweb_dir = output_dir / "fairweb_researcher"
    stage_input_dir = fairweb_dir / "ntcir_inputs"
    runner = NtcirGfrRunner(ntcir_dir, cutoff=cutoff)
    result_by_qid = {result.generation_task.topic.topic_id: result for result in results}
    generation_artifact_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    native_outputs: dict[tuple[str, str], list[str]] = defaultdict(list)

    for retrieval in artifact.retrievals:
        qid = retrieval.retrieval_task.topic.topic_id
        result = result_by_qid.get(qid)
        scoring_retrieval = result.retrieval if result is not None else retrieval
        generation_bundle = None if result is None else _build_researcher_generation_stage_topic(result)
        retrieval_eval_len = None if result is None else _generation_input_doc_count(result.retrieval)
        ranked_ids, relevant_ids, hindex_gmemb, gender_gmemb, missing_stats = _build_researcher_retrieval_stage_topic(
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
                ("hindex", "R-HINDEX", hindex_gmemb, _mean_distribution_from_gmemb(hindex_gmemb, HINDEX_BUCKETS)),
                ("gender", "R-GENDER", gender_gmemb, _mean_distribution_from_gmemb(gender_gmemb, GENDER_BUCKETS)),
            ),
            composite_components=RESEARCHER_COMPOSITE_GFR_COMPONENTS,
            missing_stats=missing_stats,
        ))

        researcher_rel_ids = _researcher_qrels_for_topic(scoring_retrieval)
        if generation_bundle is not None:
            generation_artifact_rows.append({
                "qid": qid,
                "answers": generation_bundle.strict.ranked,
                "answers_exclude_wrong_citation": generation_bundle.strict.ranked,
                "answers_include_wrong_citation": generation_bundle.included.ranked,
                "raw_answer": result.generation.answer,
                "generation_input": str(result.generation.metadata.get("generation_input", "")),
                "parse_diagnostics": dict(result.generation.metadata.get("researcher_answer_parse", {})),
            })
        for stage, citation_policy, topic, label_key in (
            (GENERATION_STAGE_CITATION_STRICT, CITATION_POLICY_EXCLUDE_WRONG,
             None if generation_bundle is None else generation_bundle.strict, "relevance_label"),
            (GENERATION_STAGE_ENTITY_RELEVANCE, CITATION_POLICY_INCLUDE_WRONG,
             None if generation_bundle is None else generation_bundle.included, "entity_relevance_label"),
        ):
            ranked_researchers = [] if topic is None else topic.ranked
            judgments = {
                str(item["researcher_item_id"]): str(item.get(label_key, item.get("relevance_label", "")))
                for item in ranked_researchers
                if str(item.get("researcher_item_id", "")).strip()
            }
            missing_stats = (
                {"missing_generation_result": 1} if topic is None
                else {} if ranked_researchers else {"no_researchers": 1}
            )
            comparison_rows.append(_score_fairweb_stage(
                runner, stage_input_dir, native_outputs,
                stage=stage,
                qid=qid,
                citation_policy=citation_policy,
                ranked_item_ids=[str(item["researcher_item_id"]) for item in ranked_researchers],
                relevant_item_ids=researcher_rel_ids,
                attributes=(
                    ("hindex", "R-HINDEX", {} if topic is None else topic.hindex_gmemb,
                     topic.hindex_distribution if ranked_researchers else _zero_distribution(HINDEX_BUCKETS)),
                    ("gender", "R-GENDER", {} if topic is None else topic.gender_gmemb,
                     topic.gender_distribution if ranked_researchers else _zero_distribution(GENDER_BUCKETS)),
                ),
                composite_components=RESEARCHER_COMPOSITE_GFR_COMPONENTS,
                missing_stats=missing_stats,
                judgments=judgments,
            ))

    return _write_fairweb_reports(
        fairweb_dir,
        answer_name="generation_researcher_answers",
        answers=generation_artifact_rows,
        comparison_fields=RESEARCHER_COMPARISON_FIELDS,
        comparison_rows=comparison_rows,
        native_outputs=native_outputs,
        attributes=(("hindex", "R-HINDEX"), ("gender", "R-GENDER")),
        summary_lines=[
            "# FairWeb Researcher Fairness Comparison",
            "",
            "Comparison convention:",
            "- retrieval stage: doc-level ranked list with researcher-induced group distributions",
            "- generation stage: researcher-level ranked list with unsupported items retained as NONREL",
            "- generation = citation-strict; generation_entity_relevance ignores citation errors but still uses current-topic relevance",
            f"- native NTCIREVAL metrics are reported at cutoff K={cutoff}",
            "",
            "Aggregate means:",
        ],
    )


class FairWebResearcherRunfileArtifactBuilder:
    """Build a researcher retrieval artifact directly from FairWeb runfile inputs."""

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
        return convert_fairweb_researcher_run_to_retrieval_artifact(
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
    "FairWebResearcherContextProcessor",
    "FairWebResearcherRunfileArtifactBuilder",
    "ResearcherProfileResolver",
    "convert_fairweb_researcher_run_to_retrieval_artifact",
    "evaluate_fairweb_researcher_workflow",
    "_build_researcher_generation_stage_topic",
    "_build_researcher_retrieval_stage_topic",
    "_gender_distribution",
    "_hindex_distribution",
]
