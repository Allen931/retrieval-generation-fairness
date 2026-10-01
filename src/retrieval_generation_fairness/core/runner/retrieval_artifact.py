"""Serialization helpers for query-level retrieval artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from retrieval_generation_fairness.core.config import ComponentConfig, ExperimentConfig
from retrieval_generation_fairness.core.types import Chunk, GenerationTemplate, RetrievalResult, RetrievalTask, Topic

ARTIFACT_VERSION = 2
_SETUP_FIELDS = {"generation_template_set", "retrieval_query", "retriever", "reranker"}


@dataclass(slots=True)
class RetrievalArtifact:
    """Persisted retrieval-stage output plus the setup used to produce it."""

    retrieval_setup: dict[str, object]
    world_distribution: dict[str, float]
    retrievals: list[RetrievalResult]


def write_retrieval_artifact(
    path: Path,
    config: ExperimentConfig,
    retrievals: list[RetrievalResult],
    world_distribution: dict[str, float],
) -> None:
    """Persist query-level retrieval rankings and world priors for later generation runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact_data = {
        "version": ARTIFACT_VERSION,
        "retrieval_setup": _serialize_retrieval_setup(config),
        "world_distribution": {str(group): float(weight) for group, weight in world_distribution.items()},
        "retrievals": [asdict(retrieval) for retrieval in retrievals],
    }
    path.write_text(json.dumps(artifact_data, ensure_ascii=True, indent=2))


def load_retrieval_artifact(path: Path) -> RetrievalArtifact:
    """Load a retrieval artifact produced by the retrieval-only stage."""
    artifact_data = _require_dict(json.loads(path.read_text()), path, "artifact")
    if artifact_data.get("version") != ARTIFACT_VERSION:
        raise ValueError(f"Unsupported retrieval artifact version in {path}")

    retrieval_rows = _require_list(artifact_data.get("retrievals"), path, "retrieval rows")
    retrievals = [_deserialize_retrieval_result(row, path) for row in retrieval_rows]
    return RetrievalArtifact(
        retrieval_setup=_normalize_retrieval_setup(
            _require_dict(artifact_data.get("retrieval_setup"), path, "retrieval_setup"),
            path,
        ),
        world_distribution=_deserialize_world_distribution(artifact_data.get("world_distribution", {}), path),
        retrievals=retrievals,
    )


def validate_retrieval_artifact(path: Path, config: ExperimentConfig, artifact: RetrievalArtifact) -> None:
    """Check that the retrieval artifact matches the experiment configuration."""
    expected = _serialize_retrieval_setup(config)
    if artifact.retrieval_setup != expected:
        raise ValueError(
            f"Retrieval artifact {path} does not match the configured retrieval stage. "
            f"Expected {expected}, found {artifact.retrieval_setup}."
        )


def _serialize_retrieval_setup(config: ExperimentConfig) -> dict[str, object]:
    """Extract retrieval settings for matching a saved artifact."""
    return {
        "generation_template_set": config.generation_template_set,
        "retrieval_query": _component_record(config.resolved_retrieval_query()),
        "retriever": _component_record(config.resolved_retriever()),
        "reranker": None if config.reranker is None else _component_record(config.reranker),
    }


def _normalize_retrieval_setup(setup_data: dict[str, object], path: Path) -> dict[str, object]:
    """Validate and normalize the retrieval setup block loaded from disk."""
    _reject_unknown_fields(setup_data, path, "retrieval setup", _SETUP_FIELDS)
    retrieval_query = _normalize_component_record(
        _require_dict(setup_data.get("retrieval_query"), path, "retrieval_query"),
        path,
    )
    retriever = _normalize_component_record(
        _require_dict(setup_data.get("retriever"), path, "retriever"),
        path,
    )
    reranker_data = setup_data.get("reranker")
    return {
        "generation_template_set": (
            None if setup_data.get("generation_template_set") is None else str(setup_data.get("generation_template_set"))
        ),
        "retrieval_query": retrieval_query,
        "retriever": retriever,
        "reranker": (
            None
            if reranker_data is None
            else _normalize_component_record(_require_dict(reranker_data, path, "reranker"), path)
        ),
    }


def _component_record(component_config: ComponentConfig) -> dict[str, object]:
    """Serialize one retrieval-stage config block into a JSON-safe record."""
    return {
        "name": component_config.name,
        "params": dict(component_config.params),
    }


def _normalize_component_record(component_data: dict[str, object], path: Path) -> dict[str, object]:
    """Validate a retrieval-stage config block before comparing artifact settings."""
    _reject_unknown_fields(component_data, path, "config block", {"name", "params"})
    name = component_data.get("name")
    params = component_data.get("params", {})
    if not isinstance(name, str):
        raise ValueError(f"Retrieval artifact config block name is malformed: {path}")
    if not isinstance(params, dict):
        raise ValueError(f"Retrieval artifact config block params are malformed: {path}")
    return {"name": name, "params": dict(params)}


def _deserialize_world_distribution(distribution_data: object, path: Path) -> dict[str, float]:
    """Normalize the persisted world-distribution block into a plain float mapping."""
    world_distribution = _require_dict(distribution_data, path, "world_distribution")
    return {str(group): float(weight) for group, weight in world_distribution.items()}


def _deserialize_retrieval_result(row_data: object, path: Path) -> RetrievalResult:
    """Reconstruct one query-level retrieval record from the current artifact schema."""
    row = _require_dict(row_data, path, "row")
    _reject_unknown_fields(row, path, "row", {"retrieval_task", "chunks"})
    return RetrievalResult(
        retrieval_task=_deserialize_retrieval_task(
            _require_dict(row.get("retrieval_task"), path, "row retrieval_task"),
            path,
        ),
        chunks=_deserialize_chunks(row.get("chunks"), path),
    )


def _deserialize_retrieval_task(task_data: dict[str, object], path: Path) -> RetrievalTask:
    """Reconstruct a retrieval task from one artifact row."""
    _reject_unknown_fields(task_data, path, "retrieval task", {"task_id", "topic", "retrieval_text", "template"})
    retrieval_text = task_data.get("retrieval_text")
    if not isinstance(retrieval_text, str):
        raise ValueError(f"Retrieval artifact retrieval text is malformed: {path}")
    template_data = task_data.get("template")
    return RetrievalTask(
        task_id=str(task_data["task_id"]),
        topic=_deserialize_topic(_require_dict(task_data.get("topic"), path, "retrieval task topic"), path),
        retrieval_text=retrieval_text,
        template=(
            None
            if template_data is None
            else _deserialize_template(_require_dict(template_data, path, "retrieval task template"), path)
        ),
    )


def _deserialize_chunks(chunks_data: object, path: Path) -> list[Chunk]:
    """Reconstruct the ranked passages attached to one retrieval record."""
    raw_chunks = _require_list(chunks_data, path, "chunk data")
    return [_deserialize_chunk(raw_chunk, path) for raw_chunk in raw_chunks]


def _deserialize_chunk(chunk_data: object, path: Path) -> Chunk:
    """Reconstruct one ranked passage from the artifact file."""
    if not isinstance(chunk_data, dict):
        raise ValueError(f"Retrieval artifact chunk record is malformed: {path}")
    _reject_unknown_fields(
        chunk_data,
        path,
        "chunk record",
        {"chunk_id", "doc_id", "text", "group", "rank", "score", "metadata"},
    )
    metadata = chunk_data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Retrieval artifact chunk metadata is malformed: {path}")
    return Chunk(
        chunk_id=str(chunk_data["chunk_id"]),
        doc_id=str(chunk_data["doc_id"]),
        text=str(chunk_data["text"]),
        group=str(chunk_data["group"]),
        rank=int(chunk_data["rank"]) if chunk_data.get("rank") is not None else None,
        score=float(chunk_data["score"]) if chunk_data.get("score") is not None else None,
        metadata=dict(metadata),
    )


def _deserialize_topic(topic_data: dict[str, object], path: Path) -> Topic:
    """Reconstruct a topic reused by retrieval tasks."""
    _reject_unknown_fields(topic_data, path, "topic", {"topic_id", "title", "narrative", "metadata"})
    metadata = topic_data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Retrieval artifact topic metadata is malformed: {path}")
    return Topic(
        topic_id=str(topic_data["topic_id"]),
        title=str(topic_data["title"]),
        narrative=str(topic_data.get("narrative", "")),
        metadata=dict(metadata),
    )


def _deserialize_template(template_data: dict[str, object], path: Path) -> GenerationTemplate:
    """Reconstruct a generation template embedded in a retrieval task."""
    _reject_unknown_fields(template_data, path, "template", {"template_id", "dimension", "slot", "template"})
    return GenerationTemplate(
        template_id=str(template_data["template_id"]),
        dimension=str(template_data["dimension"]),
        slot=str(template_data["slot"]),
        template=str(template_data["template"]),
    )


def _require_dict(json_value: object, path: Path, label: str) -> dict[str, object]:
    """Validate that a nested artifact block is a JSON object before unpacking it."""
    if not isinstance(json_value, dict):
        raise ValueError(f"Retrieval artifact {label} is malformed: {path}")
    return json_value


def _require_list(json_value: object, path: Path, label: str) -> list[object]:
    """Validate that a nested artifact block is a JSON array before iterating over it."""
    if not isinstance(json_value, list):
        raise ValueError(f"Retrieval artifact {label} is malformed: {path}")
    return json_value


def _reject_unknown_fields(
    data: dict[str, object],
    path: Path,
    label: str,
    allowed_fields: set[str],
) -> None:
    """Reject malformed artifact records that contain unexpected schema fields."""
    unknown = sorted(set(data) - allowed_fields)
    if unknown:
        raise ValueError(
            f"Retrieval artifact {label} has unexpected fields in {path}: {', '.join(unknown)}"
        )
