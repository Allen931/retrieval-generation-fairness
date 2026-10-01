"""Shared cumulative-prefix greedy engine with explicit domain adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


Vector = tuple[float, ...]
CandidateVectors = tuple[Vector, ...]
Similarity = Callable[[Sequence[float], Sequence[float]], float]
OrderKey = Callable[[str], Any]


def write_fairweb_run(path: Path, tag: str, per_qid_docids: Mapping[str, Sequence[str]]) -> None:
    """Write FairWeb's six-column run format in topic and rank order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for qid in sorted(per_qid_docids):
            for rank, doc_id in enumerate(per_qid_docids[qid], start=1):
                score = 1.0 / rank
                handle.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {tag}\n")


@dataclass(frozen=True, slots=True)
class AxisSpec:
    name: str
    target: Vector
    weight: float
    similarity: Similarity


@dataclass(frozen=True, slots=True)
class GreedyState:
    sums: tuple[Vector, ...]
    cumulative_scores: tuple[float, ...]


def natural_identifier_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def initial_state(axes: Sequence[AxisSpec]) -> GreedyState:
    return GreedyState(
        sums=tuple(tuple(0.0 for _ in axis.target) for axis in axes),
        cumulative_scores=tuple(0.0 for _ in axes),
    )


def _add_vectors(left: Vector, right: Vector) -> Vector:
    return tuple(a + b for a, b in zip(left, right, strict=True))


def objective_add(
    state: GreedyState,
    *,
    document_vectors: CandidateVectors,
    axes: Sequence[AxisSpec],
) -> tuple[float, GreedyState]:
    if len(document_vectors) != len(axes):
        raise ValueError("candidate vector count does not match axis count")
    next_sums: list[Vector] = []
    next_cumulative: list[float] = []
    for index, (axis, document_vector) in enumerate(
        zip(axes, document_vectors, strict=True)
    ):
        if len(document_vector) != len(axis.target):
            raise ValueError(f"{axis.name}: candidate vector width mismatch")
        summed = _add_vectors(state.sums[index], document_vector)
        prefix_score = (
            axis.similarity(summed, axis.target)
            if sum(document_vector) > 0.0
            else 0.0
        )
        next_sums.append(summed)
        next_cumulative.append(
            state.cumulative_scores[index] + prefix_score
        )
    next_state = GreedyState(
        sums=tuple(next_sums),
        cumulative_scores=tuple(next_cumulative),
    )
    objective = sum(
        axis.weight * next_state.cumulative_scores[index]
        for index, axis in enumerate(axes)
    )
    return objective, next_state


def greedy_rank(
    candidates: Mapping[str, CandidateVectors],
    *,
    depth: int,
    axes: Sequence[AxisSpec],
    maximize: bool,
    order_key: OrderKey,
    seed_state: GreedyState | None = None,
) -> tuple[list[str], GreedyState]:
    if depth <= 0:
        return [], seed_state or initial_state(axes)
    if depth > len(candidates):
        raise ValueError(
            f"cannot select depth={depth} from {len(candidates)} candidates"
        )
    remaining = set(candidates)
    ordered_doc_ids = sorted(candidates, key=order_key)
    selected: list[str] = []
    state = seed_state or initial_state(axes)
    epsilon = 1e-12

    for _ in range(depth):
        best_doc: str | None = None
        best_score = -1e30 if maximize else 1e30
        best_state: GreedyState | None = None
        for doc_id in ordered_doc_ids:
            if doc_id not in remaining:
                continue
            score, next_state = objective_add(
                state,
                document_vectors=candidates[doc_id],
                axes=axes,
            )
            better = (
                score > best_score + epsilon
                if maximize
                else score < best_score - epsilon
            )
            tied = abs(score - best_score) <= epsilon and (
                best_doc is None or order_key(doc_id) < order_key(best_doc)
            )
            if better or tied:
                best_doc = doc_id
                best_score = score
                best_state = next_state
        if best_doc is None or best_state is None:
            raise RuntimeError("greedy selection ended before the requested depth")
        selected.append(best_doc)
        remaining.remove(best_doc)
        state = best_state
    return selected, state
