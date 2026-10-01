"""Distribution similarities for Oracle ranking objectives."""

from __future__ import annotations

import math
from collections.abc import Sequence


Vector = tuple[float, ...]


def normalize_probability(values: Sequence[float]) -> Vector:
    weights = tuple(float(value) for value in values)
    total = sum(weights)
    if total <= 0.0:
        return tuple(0.0 for _ in weights)
    return tuple(value / total for value in weights)


def _validated_pair(left: Sequence[float], right: Sequence[float]) -> tuple[Vector, Vector]:
    left_vector = tuple(float(value) for value in left)
    right_vector = tuple(float(value) for value in right)
    if len(left_vector) != len(right_vector):
        raise ValueError("vectors must have the same length")
    if len(left_vector) < 2:
        raise ValueError("distribution metrics require at least two groups")
    if any(not math.isfinite(value) or value < 0.0 for value in (*left_vector, *right_vector)):
        raise ValueError("distribution weights must be finite and non-negative")
    return left_vector, right_vector


def js_divergence(left: Sequence[float], right: Sequence[float]) -> float:
    left_vector, right_vector = _validated_pair(left, right)
    p = normalize_probability(left_vector)
    q = normalize_probability(right_vector)
    midpoint = tuple((a + b) * 0.5 for a, b in zip(p, q, strict=True))

    def kl(values: Vector, base: Vector) -> float:
        return sum(
            value * (math.log2(value) - math.log2(reference))
            for value, reference in zip(values, base, strict=True)
            if value > 0.0
        )

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def one_minus_jsd(left: Sequence[float], right: Sequence[float]) -> float:
    return max(0.0, min(1.0, 1.0 - js_divergence(left, right)))


def rnod_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    left_vector, right_vector = _validated_pair(left, right)
    p = normalize_probability(left_vector)
    q = normalize_probability(right_vector)
    support = [index for index, value in enumerate(q) if value > 0.0]
    if not support:
        return 0.0
    category_count = len(p)
    ordinal_distance = 0.0
    for index in support:
        ordinal_distance += sum(
            abs(index - other) * (p[other] - q[other]) ** 2
            for other in range(category_count)
        )
    ordinal_distance /= float(len(support))
    rnod = math.sqrt(ordinal_distance / float(category_count - 1))
    return max(0.0, min(1.0, 1.0 - rnod))
