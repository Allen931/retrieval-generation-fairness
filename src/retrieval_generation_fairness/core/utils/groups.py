from __future__ import annotations

from collections.abc import Mapping


def normalize_distribution(values: Mapping[str, float] | None) -> dict[str, float]:
    """Normalize positive weights into a probability distribution."""
    if not values:
        return {}
    normalized = {str(name): float(value) for name, value in values.items() if float(value) > 0.0}
    total = 0.0
    for value in normalized.values():
        total += value
    if total <= 0.0:
        return {}
    return {name: value / total for name, value in normalized.items()}

