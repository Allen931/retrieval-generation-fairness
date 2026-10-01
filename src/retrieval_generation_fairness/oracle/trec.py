"""TREC marginal PAGE-GEO + GENDER linear Oracle/Worst constructor."""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from retrieval_generation_fairness.datasets.trec import (
    load_oracle_label_vectors as load_label_vectors,
    load_oracle_runfile as load_runfile,
    load_oracle_topics as load_topics,
    oracle_normalize_distribution as normalize_distribution,
)
from retrieval_generation_fairness.metrics.distribution import one_minus_jsd
from retrieval_generation_fairness.oracle.core import (
    AxisSpec,
    CandidateVectors,
    greedy_rank,
    natural_identifier_key,
)


Vector = tuple[float, ...]
PAGE_GEO_AXIS_KEY = "group_vector_page_geo"
GENDER_AXIS_KEY = "group_vector_gender"
OBJECTIVE_NAME = "linear_page_geo_gender"


@dataclass(frozen=True, slots=True)
class TopicBuildResult:
    qid: str
    oracle_doc_ids: tuple[str, ...]
    worst_doc_ids: tuple[str, ...]
    relevant_docs: int
    labeled_relevant_docs: int
    complete_attribute_relevant_docs: int
    compressed_candidate_docs: int
    missing_page_geo_relevant_docs: int
    missing_gender_relevant_docs: int
    missing_either_attribute_relevant_docs: int


def _load_json_distribution(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Gold distribution must be a JSON object: {path}")
    return normalize_distribution(
        {str(group): float(weight) for group, weight in raw.items()}
    )


def _participant_qids(runs_dir: Path) -> set[str]:
    qids: set[str] = set()
    for path in sorted(runs_dir.glob("input.*")):
        try:
            entries = load_runfile(path, depth=1)
        except Exception:
            continue
        qids.update(entry.qid for entry in entries)
    return qids


def _selected_qids(
    *,
    qid_source: str,
    topics: Mapping[str, Any],
    runs_dir: Path,
    qid_filter: Iterable[str] | None,
) -> list[str]:
    if qid_filter:
        selected = {
            str(qid).strip()
            for qid in qid_filter
            if str(qid).strip()
        }
    elif qid_source == "participant-runs":
        selected = _participant_qids(runs_dir)
    elif qid_source == "all-qrels":
        selected = set(topics)
    else:
        raise ValueError(f"Unsupported qid_source={qid_source!r}")
    return sorted(
        (qid for qid in selected if qid in topics),
        key=natural_identifier_key,
    )


def _topic_relevant_docs(topic: Any) -> list[str]:
    raw = topic.metadata.get("relevance_by_doc_id")
    if isinstance(raw, Mapping):
        return sorted(
            (
                str(doc_id)
                for doc_id, score in raw.items()
                if float(score) > 0.0
            ),
            key=natural_identifier_key,
        )
    rel_docs = topic.metadata.get("rel_docs")
    if isinstance(rel_docs, list):
        return sorted(
            (
                str(doc_id)
                for doc_id in rel_docs
                if str(doc_id).strip()
            ),
            key=natural_identifier_key,
        )
    return []


def _normalize_vector(raw: Mapping[str, object], groups: Sequence[str]) -> Vector:
    values = tuple(float(raw.get(group, 0.0)) for group in groups)
    total = sum(values)
    if total <= 0.0:
        return tuple(0.0 for _ in groups)
    return tuple(value / total for value in values)


def _aligned_groups_and_target(
    *,
    gold: Mapping[str, float],
    labels: Mapping[str, Mapping[str, object]],
    doc_ids: Iterable[str],
    axis_key: str,
    gold_path: Path,
) -> tuple[tuple[str, ...], Vector]:
    observed = {
        str(group)
        for doc_id in doc_ids
        for group in (labels.get(doc_id, {}).get(axis_key) or {})
    }
    groups = tuple(sorted(set(gold) | observed))
    target = tuple(float(gold.get(group, 0.0)) for group in groups)
    total = sum(target)
    if total <= 0.0:
        raise ValueError(
            f"Gold distribution has zero mass after group alignment: {gold_path}"
        )
    return groups, tuple(value / total for value in target)


def _compress_candidate_vectors(
    candidates: Mapping[str, CandidateVectors],
    *,
    depth: int,
) -> dict[str, CandidateVectors]:
    buckets: dict[CandidateVectors, list[str]] = {}
    for doc_id, vectors in candidates.items():
        buckets.setdefault(vectors, []).append(doc_id)
    output: dict[str, CandidateVectors] = {}
    for vectors, doc_ids in buckets.items():
        for doc_id in sorted(doc_ids, key=natural_identifier_key)[:depth]:
            output[doc_id] = vectors
    return output


def _write_task1_run(
    path: Path,
    per_topic_doc_ids: Mapping[str, Sequence[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="\n") as handle:  # type: ignore[arg-type]
        handle.write("id\tpage_id\n")
        for qid in sorted(per_topic_doc_ids, key=natural_identifier_key):
            for doc_id in per_topic_doc_ids[qid]:
                handle.write(f"{qid}\t{doc_id}\n")


def build_trec_oracle_runs(
    *,
    topics_path: Path,
    runs_dir: Path,
    labels_path: Path,
    page_geo_gold_path: Path,
    gender_gold_path: Path,
    out_dir: Path,
    depth: int = 10,
    qid_source: str = "participant-runs",
    qid_filter: Iterable[str] | None = None,
) -> dict[str, Any]:
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}")
    topics = load_topics(topics_path)
    qids = _selected_qids(
        qid_source=qid_source,
        topics=topics,
        runs_dir=runs_dir,
        qid_filter=qid_filter,
    )
    relevant_by_qid = {
        qid: _topic_relevant_docs(topics[qid]) for qid in qids
    }
    all_doc_ids = {
        doc_id
        for doc_ids in relevant_by_qid.values()
        for doc_id in doc_ids
    }
    labels = load_label_vectors(labels_path, doc_ids=all_doc_ids)
    page_geo_gold = _load_json_distribution(page_geo_gold_path)
    gender_gold = _load_json_distribution(gender_gold_path)
    page_geo_groups, page_geo_target = _aligned_groups_and_target(
        gold=page_geo_gold,
        labels=labels,
        doc_ids=all_doc_ids,
        axis_key=PAGE_GEO_AXIS_KEY,
        gold_path=page_geo_gold_path,
    )
    gender_groups, gender_target = _aligned_groups_and_target(
        gold=gender_gold,
        labels=labels,
        doc_ids=all_doc_ids,
        axis_key=GENDER_AXIS_KEY,
        gold_path=gender_gold_path,
    )
    axes = (
        AxisSpec("PAGE-GEO", page_geo_target, 0.5, one_minus_jsd),
        AxisSpec("GENDER", gender_target, 0.5, one_minus_jsd),
    )

    oracle_by_qid: dict[str, list[str]] = {}
    worst_by_qid: dict[str, list[str]] = {}
    topic_rows: list[TopicBuildResult] = []
    for qid in qids:
        relevant_doc_ids = relevant_by_qid[qid]
        raw_candidates: dict[str, CandidateVectors] = {}
        labeled_docs = 0
        complete_docs = 0
        missing_page_geo = 0
        missing_gender = 0
        missing_either = 0
        for doc_id in relevant_doc_ids:
            metadata = labels.get(doc_id, {})
            labeled_docs += int(bool(metadata))
            raw_page_geo = metadata.get(PAGE_GEO_AXIS_KEY)
            raw_gender = metadata.get(GENDER_AXIS_KEY)
            has_page_geo = isinstance(raw_page_geo, Mapping) and bool(raw_page_geo)
            has_gender = isinstance(raw_gender, Mapping) and bool(raw_gender)
            complete_docs += int(has_page_geo and has_gender)
            missing_page_geo += int(not has_page_geo)
            missing_gender += int(not has_gender)
            missing_either += int(not (has_page_geo and has_gender))
            raw_candidates[doc_id] = (
                (
                    _normalize_vector(raw_page_geo, page_geo_groups)
                    if has_page_geo
                    else tuple(0.0 for _ in page_geo_groups)
                ),
                (
                    _normalize_vector(raw_gender, gender_groups)
                    if has_gender
                    else tuple(0.0 for _ in gender_groups)
                ),
            )
        if len(raw_candidates) < depth:
            raise RuntimeError(
                f"Topic {qid}: only {len(raw_candidates)} relevant docs, "
                f"but depth={depth}"
            )
        candidates = _compress_candidate_vectors(raw_candidates, depth=depth)
        oracle_doc_ids, _ = greedy_rank(
            candidates,
            depth=depth,
            axes=axes,
            maximize=True,
            order_key=natural_identifier_key,
        )
        worst_candidates = {
            doc_id: candidates[doc_id] for doc_id in oracle_doc_ids
        }
        worst_doc_ids, _ = greedy_rank(
            worst_candidates,
            depth=depth,
            axes=axes,
            maximize=False,
            order_key=natural_identifier_key,
        )
        oracle_by_qid[qid] = oracle_doc_ids
        worst_by_qid[qid] = worst_doc_ids
        topic_rows.append(
            TopicBuildResult(
                qid=qid,
                oracle_doc_ids=tuple(oracle_doc_ids),
                worst_doc_ids=tuple(worst_doc_ids),
                relevant_docs=len(relevant_doc_ids),
                labeled_relevant_docs=labeled_docs,
                complete_attribute_relevant_docs=complete_docs,
                compressed_candidate_docs=len(candidates),
                missing_page_geo_relevant_docs=missing_page_geo,
                missing_gender_relevant_docs=missing_gender,
                missing_either_attribute_relevant_docs=missing_either,
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_path = out_dir / f"input.oracle{depth}.{OBJECTIVE_NAME}.tsv.gz"
    worst_path = out_dir / f"input.worst_oracle{depth}.{OBJECTIVE_NAME}.tsv.gz"
    manifest_path = out_dir / f"oracle{depth}.{OBJECTIVE_NAME}.manifest.json"
    existing = [
        str(path) for path in (oracle_path, worst_path, manifest_path) if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing TREC Oracle artifacts: "
            + ", ".join(existing)
        )
    _write_task1_run(oracle_path, oracle_by_qid)
    _write_task1_run(worst_path, worst_by_qid)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "PASS",
        "builder": "retrieval_generation_fairness.oracle.trec",
        "objective_name": OBJECTIVE_NAME,
        "depth": depth,
        "qid_source": qid_source,
        "qid_count": len(qids),
        "objective": {
            "combination_level": "score",
            "prefix_aggregation": "cumulative_sum_over_prefixes_1_through_k",
            "page_geo": {"metric": "1-JSD", "weight": 0.5},
            "gender": {"metric": "1-JSD", "weight": 0.5},
            "oracle": "maximize",
            "worst": "minimize_same_objective_over_oracle_document_set",
        },
        "inputs": {
            "topics": os.path.relpath(topics_path.resolve(), out_dir),
            "runs_dir": os.path.relpath(runs_dir.resolve(), out_dir),
            "labels": os.path.relpath(labels_path.resolve(), out_dir),
            "page_geo_gold": os.path.relpath(page_geo_gold_path.resolve(), out_dir),
            "gender_gold": os.path.relpath(gender_gold_path.resolve(), out_dir),
        },
        "groups": {
            "PAGE-GEO": list(page_geo_groups),
            "GENDER": list(gender_groups),
        },
        "outputs": {
            "oracle": oracle_path.name,
            "worst": worst_path.name,
            "manifest": manifest_path.name,
        },
        "topics": [
            {
                "qid": row.qid,
                "relevant_docs": row.relevant_docs,
                "labeled_relevant_docs": row.labeled_relevant_docs,
                "complete_attribute_relevant_docs": row.complete_attribute_relevant_docs,
                "compressed_candidate_docs": row.compressed_candidate_docs,
                "missing_page_geo_relevant_docs": row.missing_page_geo_relevant_docs,
                "missing_gender_relevant_docs": row.missing_gender_relevant_docs,
                "missing_either_attribute_relevant_docs": row.missing_either_attribute_relevant_docs,
                "oracle_doc_ids": list(row.oracle_doc_ids),
                "worst_doc_ids": list(row.worst_doc_ids),
                "oracle_worst_same_doc_set": (
                    set(row.oracle_doc_ids) == set(row.worst_doc_ids)
                ),
            }
            for row in topic_rows
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


__all__ = ["build_trec_oracle_runs"]
