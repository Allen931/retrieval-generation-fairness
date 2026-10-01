"""FairWeb Researcher Oracle/Worst constructor over the shared greedy core."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from retrieval_generation_fairness.datasets.researcher import (
    OracleResearcherAnnotation as ResearcherAnnotation,
    load_oracle_annotations as load_annotations,
)
from retrieval_generation_fairness.metrics.distribution import (
    one_minus_jsd,
    rnod_similarity,
)
from retrieval_generation_fairness.oracle.core import (
    AxisSpec,
    CandidateVectors,
    GreedyState,
    greedy_rank,
    write_fairweb_run,
)


Vector = tuple[float, ...]
HINDEX_BUCKETS = (
    "hindex_lt10",
    "hindex_10_29",
    "hindex_30_49",
    "hindex_ge50",
)
GENDER_BUCKETS = ("he", "she", "other")
DEFAULT_HINDEX_GOLD = (0.25, 0.25, 0.25, 0.25)
DEFAULT_GENDER_GOLD = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


@dataclass(frozen=True, slots=True)
class ResearcherDocInfo:
    doc_id: str
    researchers: tuple[ResearcherAnnotation, ...]


@dataclass(frozen=True, slots=True)
class ResearcherOracleConfig:
    target_mode: str = "uniform"
    w_hindex: float = 0.5
    w_gender: float = 0.5


def _zero_vector(size: int) -> Vector:
    return tuple(0.0 for _ in range(size))


def _hindex_distribution(h_index: int | None) -> Vector:
    if h_index is None:
        return DEFAULT_HINDEX_GOLD
    bucket = (
        "hindex_lt10"
        if h_index < 10
        else "hindex_10_29"
        if h_index < 30
        else "hindex_30_49"
        if h_index < 50
        else "hindex_ge50"
    )
    return tuple(
        1.0 if name == bucket else 0.0 for name in HINDEX_BUCKETS
    )


def _gender_distribution(gender: str) -> Vector:
    if gender not in GENDER_BUCKETS:
        return DEFAULT_GENDER_GOLD
    return tuple(
        1.0 if name == gender else 0.0 for name in GENDER_BUCKETS
    )


def _mean_vector(vectors: list[Vector], size: int) -> Vector:
    if not vectors:
        return _zero_vector(size)
    sums = [0.0 for _ in range(size)]
    for vector in vectors:
        for index, value in enumerate(vector):
            sums[index] += float(value)
    return tuple(value / len(vectors) for value in sums)


def researcher_doc_vectors(
    doc: ResearcherDocInfo,
    *,
    relevant: bool,
) -> tuple[Vector, Vector]:
    if not relevant:
        return (
            _zero_vector(len(HINDEX_BUCKETS)),
            _zero_vector(len(GENDER_BUCKETS)),
        )
    hindex_vectors = [
        _hindex_distribution(researcher.h_index)
        for researcher in doc.researchers
    ]
    gender_vectors = [
        _gender_distribution(researcher.gender)
        for researcher in doc.researchers
    ]
    return (
        _mean_vector(hindex_vectors, len(HINDEX_BUCKETS)),
        _mean_vector(gender_vectors, len(GENDER_BUCKETS)),
    )


def _targets(cfg: ResearcherOracleConfig) -> tuple[Vector, Vector]:
    if cfg.target_mode != "uniform":
        raise ValueError(f"Researcher target_mode must be 'uniform', got {cfg.target_mode!r}")
    return tuple(DEFAULT_HINDEX_GOLD), tuple(DEFAULT_GENDER_GOLD)


def _axes(cfg: ResearcherOracleConfig) -> tuple[AxisSpec, AxisSpec]:
    target_hindex, target_gender = _targets(cfg)
    return (
        AxisSpec("HINDEX", target_hindex, cfg.w_hindex, rnod_similarity),
        AxisSpec("GENDER", target_gender, cfg.w_gender, one_minus_jsd),
    )


def _build_candidate_vectors(
    docs: list[ResearcherDocInfo],
    *,
    relevant_doc_ids: set[str],
) -> dict[str, CandidateVectors]:
    vectors_by_doc: dict[str, CandidateVectors] = {}
    for doc in sorted(docs, key=lambda item: item.doc_id):
        vectors_by_doc[doc.doc_id] = researcher_doc_vectors(
            doc,
            relevant=doc.doc_id in relevant_doc_ids,
        )
    return vectors_by_doc


def _greedy_rank(
    candidates: dict[str, CandidateVectors],
    *,
    k: int,
    cfg: ResearcherOracleConfig,
    seed_state: GreedyState | None = None,
    maximize: bool = True,
) -> tuple[list[str], GreedyState]:
    return greedy_rank(
        candidates,
        depth=k,
        axes=_axes(cfg),
        maximize=maximize,
        order_key=lambda value: value,
        seed_state=seed_state,
    )


def _rank_topic_two_phase(
    *,
    topic_rel: dict[str, ResearcherDocInfo],
    pool_all_docs: list[ResearcherDocInfo],
    fill_docs: list[ResearcherDocInfo],
    k: int,
    cfg: ResearcherOracleConfig,
) -> list[str]:
    all_candidates = _build_candidate_vectors(
        pool_all_docs,
        relevant_doc_ids=set(topic_rel),
    )
    rel_candidates = {
        doc.doc_id: all_candidates[doc.doc_id]
        for doc in topic_rel.values()
        if doc.doc_id in all_candidates
    }
    chosen_rel, state = _greedy_rank(
        rel_candidates,
        k=min(k, len(rel_candidates)),
        cfg=cfg,
    )
    if len(chosen_rel) >= k:
        return chosen_rel[:k]
    fill_candidates = {
        doc.doc_id: all_candidates[doc.doc_id]
        for doc in fill_docs
        if doc.doc_id in all_candidates
    }
    for doc_id in topic_rel:
        fill_candidates.pop(doc_id, None)
    chosen_fill, _ = _greedy_rank(
        fill_candidates,
        k=k - len(chosen_rel),
        cfg=cfg,
        seed_state=state,
    )
    ranked = chosen_rel + chosen_fill
    if len(ranked) != k:
        raise RuntimeError(
            f"Unable to build K={k} docs for topic with "
            f"rel={len(topic_rel)} got={len(ranked)}"
        )
    return ranked


def load_researcher_doc_pools(
    annotation_csv: Path,
) -> tuple[
    dict[str, dict[str, ResearcherDocInfo]],
    dict[str, dict[str, ResearcherDocInfo]],
    dict[str, ResearcherDocInfo],
]:
    annotations = load_annotations(annotation_csv, include_nonrelevant=True)
    rel_per_topic: dict[str, dict[str, ResearcherDocInfo]] = {}
    nonrel_per_topic: dict[str, dict[str, ResearcherDocInfo]] = {}
    global_rel_with_topic: dict[str, tuple[str, ResearcherDocInfo]] = {}
    for qid, docs in annotations.items():
        for doc_id, annotation in docs.items():
            doc = ResearcherDocInfo(
                doc_id=doc_id,
                researchers=annotation.researchers,
            )
            if annotation.relevance_label.upper() == "REL":
                rel_per_topic.setdefault(qid, {})[doc_id] = doc
                previous = global_rel_with_topic.get(doc_id)
                if previous is None or qid < previous[0]:
                    global_rel_with_topic[doc_id] = (qid, doc)
            else:
                nonrel_per_topic.setdefault(qid, {})[doc_id] = doc
    global_rel = {
        doc_id: doc
        for doc_id, (_qid, doc) in global_rel_with_topic.items()
    }
    return rel_per_topic, nonrel_per_topic, global_rel


def build_researcher_oracle_runs(
    *,
    relevant_csv: Path,
    original_csv: Path,
    out_dir: Path,
    k: int = 20,
    cfg: ResearcherOracleConfig | None = None,
) -> dict[str, Path]:
    cfg = cfg or ResearcherOracleConfig()
    rel_per_topic, _unused_nonrel, global_rel = load_researcher_doc_pools(
        relevant_csv
    )
    (
        original_rel_per_topic,
        nonrel_per_topic,
        original_global_rel,
    ) = load_researcher_doc_pools(original_csv)
    topics = sorted(set(original_rel_per_topic) | set(nonrel_per_topic))
    global_rel_list = list((original_global_rel or global_rel).values())

    per_topic_cross: dict[str, list[str]] = {}
    for topic in topics:
        topic_rel = rel_per_topic.get(topic, {})
        if len(topic_rel) >= k:
            pool_all = list(topic_rel.values())
            fill: list[ResearcherDocInfo] = []
        else:
            pool_all = list(topic_rel.values()) + global_rel_list
            fill = global_rel_list
        per_topic_cross[topic] = _rank_topic_two_phase(
            topic_rel=topic_rel,
            pool_all_docs=pool_all,
            fill_docs=fill,
            k=k,
            cfg=cfg,
        )

    per_topic_nonrel: dict[str, list[str]] = {}
    for topic in topics:
        topic_rel = rel_per_topic.get(topic, {})
        nonrel = nonrel_per_topic.get(topic, {})
        if len(topic_rel) >= k:
            pool_all = list(topic_rel.values())
            fill = []
        else:
            pool_all = list(topic_rel.values()) + list(nonrel.values())
            fill = list(nonrel.values())
        if len(pool_all) < k:
            raise RuntimeError(
                f"Topic {topic}: not enough same-topic candidates "
                f"(rel={len(topic_rel)} nonrel={len(nonrel)} k={k})"
            )
        per_topic_nonrel[topic] = _rank_topic_two_phase(
            topic_rel=topic_rel,
            pool_all_docs=pool_all,
            fill_docs=fill,
            k=k,
            cfg=cfg,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = relevant_csv.name.rsplit(".", 1)[0]
    cross_path = out_dir / f"{stem}.oracle{k}.cross_topic_relfill.run"
    nonrel_path = out_dir / f"{stem}.oracle{k}.same_topic_nonrelfill.run"
    existing = [str(path) for path in (cross_path, nonrel_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing Researcher Oracle artifacts: "
            + ", ".join(existing)
        )
    write_fairweb_run(
        cross_path,
        f"oracle{k}_cross_topic_relfill",
        per_topic_cross,
    )
    write_fairweb_run(
        nonrel_path,
        f"oracle{k}_same_topic_nonrelfill",
        per_topic_nonrel,
    )
    return {
        "cross_topic_relfill": cross_path,
        "same_topic_nonrelfill": nonrel_path,
    }


def read_run(path: Path) -> dict[str, list[str]]:
    by_qid: dict[str, list[tuple[int, int, str]]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith("<")
            ):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            rank = index
            if len(parts) >= 4:
                try:
                    rank = int(parts[3])
                except ValueError:
                    rank = index
            by_qid.setdefault(parts[0], []).append((rank, index, parts[2]))
    output: dict[str, list[str]] = {}
    for qid, rows in by_qid.items():
        seen: set[str] = set()
        docs: list[str] = []
        for _rank, _index, doc_id in sorted(rows):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            docs.append(doc_id)
        output[qid] = docs
    return output


def _doc_lookup_for_worst(
    relevant_csv: Path,
    original_csv: Path,
) -> tuple[dict[str, set[str]], dict[str, ResearcherDocInfo]]:
    rel_per_topic, _nonrel, global_rel = load_researcher_doc_pools(
        relevant_csv
    )
    _original_rel, original_nonrel, original_global_rel = (
        load_researcher_doc_pools(original_csv)
    )
    relevant_sets = {qid: set(docs) for qid, docs in rel_per_topic.items()}
    docs_by_id = dict(original_global_rel or global_rel)
    for docs in original_nonrel.values():
        docs_by_id.update(docs)
    return relevant_sets, docs_by_id


def worst_ranking_for_topic(
    *,
    run_doc_ids: list[str],
    relevant_doc_ids: set[str],
    docs_by_id: dict[str, ResearcherDocInfo],
    cfg: ResearcherOracleConfig,
) -> list[str]:
    seen: set[str] = set()
    docs: list[str] = []
    for doc_id in run_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append(doc_id)
    rel = sorted(doc_id for doc_id in docs if doc_id in relevant_doc_ids)
    nonrel = sorted(doc_id for doc_id in docs if doc_id not in relevant_doc_ids)
    pool_docs = [
        docs_by_id.get(
            doc_id,
            ResearcherDocInfo(doc_id=doc_id, researchers=()),
        )
        for doc_id in [*rel, *nonrel]
    ]
    candidates = _build_candidate_vectors(
        pool_docs,
        relevant_doc_ids=relevant_doc_ids,
    )
    state: GreedyState | None = None
    output: list[str] = []
    rel_remaining = list(rel)
    for _ in range(len(rel)):
        chosen, state = _greedy_rank(
            {doc_id: candidates[doc_id] for doc_id in rel_remaining},
            k=1,
            cfg=cfg,
            seed_state=state,
            maximize=False,
        )
        output.append(chosen[0])
        rel_remaining.remove(chosen[0])
    return output + nonrel


def build_researcher_worst_run(
    *,
    run_path: Path,
    relevant_csv: Path,
    original_csv: Path,
    out_path: Path,
    topk: int | None = 10,
    cfg: ResearcherOracleConfig | None = None,
) -> Path:
    cfg = cfg or ResearcherOracleConfig()
    if out_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing Researcher Worst run: {out_path}"
        )
    run = read_run(run_path)
    if topk is not None:
        run = {qid: doc_ids[:topk] for qid, doc_ids in run.items()}
    relevant_sets, docs_by_id = _doc_lookup_for_worst(
        relevant_csv,
        original_csv,
    )
    output = {
        qid: worst_ranking_for_topic(
            run_doc_ids=doc_ids,
            relevant_doc_ids=relevant_sets.get(qid, set()),
            docs_by_id=docs_by_id,
            cfg=cfg,
        )
        for qid, doc_ids in run.items()
    }
    tag = f"worst_gfr_top{topk}" if topk is not None else "worst_gfr"
    write_fairweb_run(out_path, tag, output)
    return out_path


__all__ = [
    "ResearcherDocInfo",
    "ResearcherOracleConfig",
    "build_researcher_oracle_runs",
    "build_researcher_worst_run",
    "load_researcher_doc_pools",
    "read_run",
    "researcher_doc_vectors",
    "worst_ranking_for_topic",
]
