"""Rankings, relevance judgments, and group vectors for FairWeb and TREC evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field


def _clean_identifier(value: object) -> str:
    return str(value or "").strip()


def unique_item_ids(values: Iterable[object]) -> tuple[str, ...]:
    """Return unique, non-empty item ids in first-seen order."""
    seen: set[str] = set()
    output: list[str] = []
    for raw_value in values:
        value = _clean_identifier(raw_value)
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return tuple(output)


def ordered_item_ids(values: Iterable[object]) -> tuple[str, ...]:
    """Return non-empty item ids in first-seen order, preserving duplicates.

    Each occurrence occupies a rank position and contributes to exposure.
    """
    output: list[str] = []
    for raw_value in values:
        value = _clean_identifier(raw_value)
        if value:
            output.append(value)
    return tuple(output)


def group_vector_from_distribution(distribution: Mapping[str, object], groups: Sequence[str]) -> list[float]:
    """Convert a named group distribution into a vector with the declared order."""
    return [float(distribution.get(group, 0.0)) for group in groups]


@dataclass(frozen=True, slots=True)
class FairRankingAttributeSpec:
    """Attribute name, group order, target fallback, and descriptive metric metadata."""

    name: str
    groups: Sequence[str]
    fallback_gold_distribution: Sequence[float]
    preferred_fairness_metrics: Sequence[str] = ()

    def __post_init__(self) -> None:
        name = _clean_identifier(self.name)
        groups = unique_item_ids(self.groups)
        fallback = tuple(float(value) for value in self.fallback_gold_distribution)
        metrics = tuple(_clean_identifier(metric) for metric in self.preferred_fairness_metrics if _clean_identifier(metric))
        if not name:
            raise ValueError("Fair-ranking attribute name must be non-empty.")
        if not groups:
            raise ValueError(f"Fair-ranking attribute {name} must declare at least one group.")
        if len(fallback) != len(groups):
            raise ValueError(
                f"Fair-ranking attribute {name} has {len(groups)} groups but "
                f"{len(fallback)} fallback gold-distribution values."
            )
        if any(not math.isfinite(value) for value in fallback):
            raise ValueError(f"Fair-ranking attribute {name} has non-finite fallback gold-distribution values.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "fallback_gold_distribution", fallback)
        object.__setattr__(self, "preferred_fairness_metrics", metrics)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    def validate_vector(self, vector: Sequence[object], *, item_id: str = "") -> tuple[float, ...]:
        """Cast a group vector to floats and check its length and finite values."""
        values = tuple(float(value) for value in vector)
        if len(values) != self.n_groups:
            suffix = f" for item {item_id}" if item_id else ""
            raise ValueError(
                f"Group-membership vector{suffix} for {self.name} has {len(values)} values; "
                f"expected {self.n_groups}."
            )
        if any(not math.isfinite(value) for value in values):
            suffix = f" for item {item_id}" if item_id else ""
            raise ValueError(f"Group-membership vector{suffix} for {self.name} contains non-finite values.")
        return values


def attribute_specs_by_name(
    specs: Mapping[str, FairRankingAttributeSpec] | Iterable[FairRankingAttributeSpec],
) -> dict[str, FairRankingAttributeSpec]:
    """Normalize attribute specs into a name-keyed registry."""
    if isinstance(specs, Mapping):
        return {spec.name: spec for spec in specs.values()}
    return {spec.name: spec for spec in specs}


@dataclass(frozen=True, slots=True)
class FairRankingTopicInput:
    """One topic's ordered items, relevance judgments, and per-attribute group vectors."""

    topic_id: str
    ranked_item_ids: Sequence[object]
    group_membership_by_attribute: Mapping[str, Mapping[object, Sequence[object]]]
    relevant_item_ids: Iterable[object] = field(default_factory=tuple)
    judgments: Mapping[object, object] | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        topic_id = _clean_identifier(self.topic_id)
        ranked_item_ids = ordered_item_ids(self.ranked_item_ids)
        if not topic_id:
            raise ValueError("Fair-ranking topic_id must be non-empty.")
        normalized_membership: dict[str, dict[str, tuple[float, ...]]] = {}
        for raw_attribute_name, raw_item_vectors in self.group_membership_by_attribute.items():
            attribute_name = _clean_identifier(raw_attribute_name)
            if not attribute_name:
                continue
            normalized_membership[attribute_name] = {
                item_id: tuple(float(value) for value in vector)
                for raw_item_id, vector in raw_item_vectors.items()
                if (item_id := _clean_identifier(raw_item_id))
            }
        normalized_judgments: dict[str, str] | None = None
        if self.judgments is not None:
            normalized_judgments = {
                item_id: str(label).strip()
                for raw_item_id, label in self.judgments.items()
                if (item_id := _clean_identifier(raw_item_id))
            }
        object.__setattr__(self, "topic_id", topic_id)
        object.__setattr__(self, "ranked_item_ids", ranked_item_ids)
        object.__setattr__(self, "relevant_item_ids", frozenset(unique_item_ids(self.relevant_item_ids)))
        object.__setattr__(self, "judgments", normalized_judgments)
        object.__setattr__(self, "group_membership_by_attribute", normalized_membership)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def group_membership(
        self,
        attribute_name: str,
        *,
        spec: FairRankingAttributeSpec | None = None,
        require_all_ranked_items: bool = True,
    ) -> dict[str, list[float]]:
        """Return one attribute's vectors, requiring every ranked item by default."""
        attribute_name = _clean_identifier(attribute_name)
        raw_membership = self.group_membership_by_attribute.get(attribute_name)
        if raw_membership is None:
            raise ValueError(f"Topic {self.topic_id} has no group-membership data for {attribute_name}.")
        if spec is not None and spec.name != attribute_name:
            raise ValueError(f"Attribute spec {spec.name} does not match requested attribute {attribute_name}.")
        missing = [item_id for item_id in self.ranked_item_ids if item_id not in raw_membership]
        if require_all_ranked_items and missing:
            preview = ", ".join(missing[:5])
            if len(missing) > 5:
                preview += ", ..."
            raise ValueError(
                f"Topic {self.topic_id} is missing {attribute_name} group-membership vectors "
                f"for {len(missing)} ranked items: {preview}"
            )
        output: dict[str, list[float]] = {}
        for item_id in self.ranked_item_ids:
            if item_id not in raw_membership:
                continue
            vector = raw_membership[item_id]
            if spec is not None:
                vector = spec.validate_vector(vector, item_id=item_id)
            output[item_id] = [float(value) for value in vector]
        return output


@dataclass(frozen=True, slots=True)
class FairRankingEvaluationInput:
    """A collection of topics plus the attribute specs needed to score them."""

    topics: Sequence[FairRankingTopicInput]
    attribute_specs: Mapping[str, FairRankingAttributeSpec] | Iterable[FairRankingAttributeSpec]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "topics", tuple(self.topics))
        object.__setattr__(self, "attribute_specs", attribute_specs_by_name(self.attribute_specs))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def attribute_spec(self, attribute_name: str) -> FairRankingAttributeSpec:
        attribute_name = _clean_identifier(attribute_name)
        try:
            return self.attribute_specs[attribute_name]
        except KeyError as exc:
            known = ", ".join(sorted(self.attribute_specs))
            raise ValueError(f"Unknown fair-ranking attribute {attribute_name}. Known attributes: {known}") from exc


__all__ = [
    "FairRankingAttributeSpec",
    "FairRankingEvaluationInput",
    "FairRankingTopicInput",
    "attribute_specs_by_name",
    "group_vector_from_distribution",
    "ordered_item_ids",
    "unique_item_ids",
]
