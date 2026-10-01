"""Configuration objects shared by inference and evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

EXPERIMENT_CONFIG_FIELDS = {
    "dataset",
    "generation_template_set",
    "retrieval_query",
    "retriever",
    "reranker",
    "retrieval_artifact_builder",
    "context_processor",
    "generator",
    "writer",
    "reporters",
    "passage_top_k",
}
DATASET_CONFIG_FIELDS = {"world_distribution_path", "output_dir"}
_LEGACY_DATASET_FIELDS = {
    "topics_path",
    "topics_format",
    "corpus_path",
    "corpus_format",
    "world_distribution_format",
}
COMPONENT_CONFIG_FIELDS = {"name", "params"}


@dataclass(slots=True)
class ComponentConfig:
    """A named stage and its parameters."""

    name: str
    params: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class DatasetConfig:
    """Output location and the optional TREC target fallback."""

    world_distribution_path: str | None = None
    output_dir: str | None = None


@dataclass(slots=True)
class ExperimentConfig:
    """Prepared settings shared by inference and saved-answer evaluation."""

    dataset: DatasetConfig
    generation_template_set: str
    retrieval_query: ComponentConfig | None
    retriever: ComponentConfig | None
    reranker: ComponentConfig | None
    # Runfile builders identify the source used in retrieval artifacts.
    retrieval_artifact_builder: ComponentConfig | None
    context_processor: ComponentConfig | None
    generator: ComponentConfig
    writer: ComponentConfig
    # Reporters write domain evaluation reports.
    reporters: list[ComponentConfig] = field(default_factory=list)
    passage_top_k: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize the configured components and stage settings."""
        data = asdict(self)
        for name in ("retrieval_query", "retriever", "reranker"):
            if data[name] is None:
                del data[name]
        return data

    def resolved_retrieval_query(self) -> ComponentConfig:
        """Use the configured query builder or the topic title and narrative."""
        return self.retrieval_query or ComponentConfig("topic_title_narrative")

    def resolved_retriever(self) -> ComponentConfig:
        """Return the ranking-source metadata recorded in retrieval artifacts."""
        if self.retriever is not None:
            return self.retriever
        if self.retrieval_artifact_builder is not None:
            return ComponentConfig(
                "external_artifact", {"source": self.retrieval_artifact_builder.name}
            )
        raise ValueError("Configure a retriever or retrieval_artifact_builder")

    def retrieval_depth(self) -> int | None:
        """Read the ranking depth from retrieval settings."""
        return component_top_k(self.reranker) or component_top_k(self.retriever)

    def resolved_passage_top_k(self) -> int | None:
        """Return the number of passages consumed by generation."""
        if self.passage_top_k is not None:
            return _positive_int(self.passage_top_k, field_name="passage_top_k")
        depth = self.retrieval_depth()
        return _positive_int(depth, field_name="retrieval top_k") if depth is not None else None


def deep_merge_dicts(target: dict[str, object], updates: dict[str, object]) -> None:
    """Merge nested settings from an inherited experiment config."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge_dicts(target[key], value)
        else:
            target[key] = value


def load_raw_config(path: str | Path) -> dict[str, object]:
    """Read JSON and merge the configuration referenced by extends."""
    config_path = Path(path)
    raw = json.loads(config_path.read_text())
    extends = raw.get("extends")
    if not isinstance(extends, str):
        return raw

    base_path = Path(extends)
    if not base_path.is_absolute():
        base_path = config_path.parent / base_path

    merged = load_raw_config(base_path)
    child = {key: value for key, value in raw.items() if key != "extends"}
    deep_merge_dicts(merged, child)
    return merged


def _require_dict(data: object, *, label: str) -> dict[str, object]:
    """Require a JSON object."""
    if not isinstance(data, dict):
        raise TypeError(f"{label} must be a JSON object")
    return data


def _reject_unknown_fields(data: dict[str, object], *, allowed: set[str], label: str) -> None:
    """Check configuration field names."""
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} field(s): {', '.join(unknown)}")


def _component(data: dict[str, object] | None, *, label: str) -> ComponentConfig | None:
    """Parse one optional stage configuration."""
    if data is None:
        return None
    data = _require_dict(data, label=label)
    _reject_unknown_fields(data, allowed=COMPONENT_CONFIG_FIELDS, label=label)
    return ComponentConfig(name=str(data["name"]), params=dict(data.get("params", {})))


def component_top_k(component: ComponentConfig | None) -> int | None:
    """Read an optional ranking depth."""
    if component is None:
        return None
    value = component.params.get("top_k")
    if value is None:
        return None
    return _positive_int(value, field_name=f"{component.name}.top_k")


def _positive_int(value: object, *, field_name: str) -> int:
    """Read a positive integer."""
    number = int(value)
    if number <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return number


def parse_experiment_config(raw: dict[str, object]) -> ExperimentConfig:
    """Parse stage settings into an ExperimentConfig."""
    _reject_unknown_fields(
        raw,
        allowed=EXPERIMENT_CONFIG_FIELDS | {"chunker"},
        label="experiment config",
    )
    dataset_raw = _require_dict(raw["dataset"], label="dataset")
    _reject_unknown_fields(
        dataset_raw,
        allowed=DATASET_CONFIG_FIELDS | _LEGACY_DATASET_FIELDS,
        label="dataset",
    )
    dataset = DatasetConfig(
        **{name: value for name, value in dataset_raw.items() if name in DATASET_CONFIG_FIELDS}
    )
    reporters_raw = raw.get("reporters", [])
    if not isinstance(reporters_raw, list):
        raise TypeError("reporters must be a JSON array")
    return ExperimentConfig(
        dataset=dataset,
        generation_template_set=str(raw["generation_template_set"]),
        retrieval_query=_component(raw.get("retrieval_query"), label="retrieval_query"),
        retriever=_component(raw.get("retriever"), label="retriever"),
        reranker=_component(raw.get("reranker"), label="reranker"),
        retrieval_artifact_builder=_component(
            raw.get("retrieval_artifact_builder"), label="retrieval_artifact_builder"
        ),
        context_processor=_component(raw.get("context_processor"), label="context_processor"),
        generator=_component(_require_dict(raw["generator"], label="generator"), label="generator"),
        writer=_component(_require_dict(raw["writer"], label="writer"), label="writer"),
        reporters=[
            _component(_require_dict(component, label="reporters[]"), label="reporters[]")
            for component in reporters_raw
        ],
        passage_top_k=int(raw["passage_top_k"]) if raw.get("passage_top_k") is not None else None,
    )
