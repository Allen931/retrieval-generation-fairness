"""Movie Oracle/Worst construction.

Greedy ranking over movie relevance, vote-count groups, and country groups.
Targets can be uniform or derived from the candidate pool.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from retrieval_generation_fairness.datasets.movie import (
    DocInfo,
    Movie,
    load_movie_metadata_index,
    load_nonrel_from_original,
    load_oracle_relevant_sets,
    load_relevant,
    read_run,
    topics_from_original,
)
from retrieval_generation_fairness.oracle.core import write_fairweb_run

def votes_bin_index(v: int) -> int:
    if v < 100:
        return 0
    if v < 10000:
        return 1
    if v < 1000000:
        return 2
    return 3
REGIONS = ['Africa', 'America', 'Antarctica', 'Asia', 'Caribbean', 'Europe', 'Middle East', 'Oceania']
REGION_INDEX = {name: i for i, name in enumerate(REGIONS)}

def norm_country_name(s: str) -> str:
    s = s.strip().lower()
    s = re.sub('\\s+', ' ', s)
    s = s.replace('.', '')
    return s
AFRICA = {'algeria', 'angola', 'benin', 'botswana', 'burkina faso', 'burundi', 'cabo verde', 'cape verde', 'cameroon', 'central african republic', 'chad', 'comoros', 'congo', 'democratic republic of the congo', 'drc', 'djibouti', 'egypt', 'equatorial guinea', 'eritrea', 'eswatini', 'swaziland', 'ethiopia', 'gabon', 'gambia', 'ghana', 'guinea', 'guinea-bissau', "cote d'ivoire", 'ivory coast', 'kenya', 'lesotho', 'liberia', 'libya', 'madagascar', 'malawi', 'mali', 'mauritania', 'mauritius', 'morocco', 'mozambique', 'namibia', 'niger', 'nigeria', 'rwanda', 'sao tome and principe', 'senegal', 'seychelles', 'sierra leone', 'somalia', 'south africa', 'sudan', 'south sudan', 'tanzania', 'togo', 'tunisia', 'uganda', 'western sahara', 'zambia', 'zimbabwe', 'reunion', 'mayotte'}
AMERICAS = {'united states', 'united states of america', 'usa', 'us', 'u s a', 'u s', 'america', 'canada', 'mexico', 'greenland', 'bermuda', 'guatemala', 'belize', 'el salvador', 'honduras', 'nicaragua', 'costa rica', 'panama', 'colombia', 'venezuela', 'ecuador', 'peru', 'bolivia', 'paraguay', 'chile', 'argentina', 'uruguay', 'brazil', 'guyana', 'suriname', 'french guiana', 'saint pierre and miquelon', 'falkland islands'}
CARIBBEAN = {'bahamas', 'barbados', 'jamaica', 'trinidad and tobago', 'trinidad & tobago', 'dominica', 'saint lucia', 'st lucia', 'saint vincent and the grenadines', 'grenada', 'antigua and barbuda', 'st kitts and nevis', 'saint kitts and nevis', 'haiti', 'dominican republic', 'cuba', 'puerto rico', 'aruba', 'curacao', 'curaçao', 'martinique', 'guadeloupe', 'turks and caicos islands', 'cayman islands', 'british virgin islands', 'u.s. virgin islands', 'us virgin islands', 'anguilla', 'montserrat', 'saint barthélemy', 'st barthelemy', 'saint martin', 'saint maarten'}
ANTARCTICA = {'antarctica'}
ASIA = {'china', "people's republic of china", 'prc', 'hong kong', 'macau', 'macao', 'taiwan', 'japan', 'south korea', 'republic of korea', 'korea', 'north korea', "democratic people's republic of korea", 'dprk', 'mongolia', 'india', 'pakistan', 'bangladesh', 'sri lanka', 'nepal', 'bhutan', 'maldives', 'thailand', 'vietnam', 'laos', 'myanmar', 'burma', 'cambodia', 'indonesia', 'philippines', 'malaysia', 'singapore', 'brunei', 'timor-leste', 'east timor', 'uzbekistan', 'kazakhstan', 'kyrgyzstan', 'tajikistan', 'turkmenistan', 'russia', 'georgia', 'armenia', 'azerbaijan', 'afghanistan'}
MIDDLE_EAST = {'turkey', 'cyprus', 'iran', 'iraq', 'israel', 'palestine', 'palestinian territories', 'west bank', 'gaza', 'jordan', 'lebanon', 'syria', 'saudi arabia', 'uae', 'united arab emirates', 'qatar', 'bahrain', 'kuwait', 'oman', 'yemen', 'egypt'}
EUROPE = {'united kingdom', 'uk', 'great britain', 'england', 'scotland', 'wales', 'northern ireland', 'ireland', 'iceland', 'norway', 'sweden', 'finland', 'denmark', 'faroe islands', 'estonia', 'latvia', 'lithuania', 'russia', 'belarus', 'ukraine', 'moldova', 'poland', 'czech republic', 'czechia', 'slovakia', 'hungary', 'germany', 'austria', 'switzerland', 'liechtenstein', 'france', 'monaco', 'luxembourg', 'netherlands', 'belgium', 'spain', 'portugal', 'andorra', 'gibraltar', 'italy', 'san marino', 'vatican city', 'holy see', 'malta', 'slovenia', 'croatia', 'bosnia and herzegovina', 'serbia', 'montenegro', 'kosovo', 'albania', 'north macedonia', 'macedonia', 'greece', 'bulgaria', 'romania'}
OCEANIA = {'australia', 'new zealand', 'papua new guinea', 'fiji', 'samoa', 'american samoa', 'tonga', 'tuvalu', 'kiribati', 'solomon islands', 'vanuatu', 'nauru', 'palau', 'micronesia', 'marshall islands', 'new caledonia', 'french polynesia', 'cook islands', 'niue', 'tokelau', 'guam', 'northern mariana islands', 'norfolk island', 'pitcairn islands', 'wallis and futuna'}

def country_to_regions(country: str) -> List[str]:
    c = norm_country_name(country)
    out = set()
    if c in CARIBBEAN:
        out.add('Caribbean')
    if c in MIDDLE_EAST:
        out.add('Middle East')
    if c in ANTARCTICA:
        out.add('Antarctica')
    if c in AFRICA:
        out.add('Africa')
    if c in AMERICAS:
        out.add('America')
    if c in ASIA:
        out.add('Asia')
    if c in EUROPE:
        out.add('Europe')
    if c in OCEANIA:
        out.add('Oceania')
    alias = {'u s a': 'united states', 'u s': 'united states', 'u k': 'united kingdom', 'korea, south': 'south korea', 'korea, north': 'north korea', 'côte d’ivoire': "cote d'ivoire", 'cote d’ivoire': "cote d'ivoire", 'svalbard': 'norway', 'england, uk': 'england', 'scotland, uk': 'scotland', 'wales, uk': 'wales'}
    if c in alias:
        return country_to_regions(alias[c])
    return list(out)

def normalize_prob(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    s = float(np.sum(v))
    return v / s if s > 0 else v

def rnod_similarity(p: np.ndarray, q: np.ndarray) -> float:
    p = normalize_prob(p)
    q = normalize_prob(q)
    assert p.shape == q.shape, 'vectors must have same length'
    assert np.isclose(p.sum(), 1.0, atol=1e-06)
    assert np.isclose(q.sum(), 1.0, atol=1e-06)
    C = len(p)
    C_star = [i for i in range(C) if q[i] > 0]
    if not C_star:
        return 0.0
    DW = []
    for i in C_star:
        dw_i = 0.0
        for j in range(C):
            dw_i += abs(i - j) * (p[j] - q[j]) ** 2
        DW.append(dw_i)
    OD = float(np.mean(DW))
    RNOD = np.sqrt(OD / (C - 1))
    sim = 1.0 - RNOD
    return max(0.0, min(1.0, sim))

def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = normalize_prob(p)
    q = normalize_prob(q)
    assert p.shape == q.shape
    assert np.isclose(p.sum(), 1.0, atol=1e-06)
    assert np.isclose(q.sum(), 1.0, atol=1e-06)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * (np.log2(a[mask]) - np.log2(b[mask]))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def one_minus_jsd(p: np.ndarray, q: np.ndarray) -> float:
    return max(0.0, min(1.0, 1.0 - js_divergence(p, q)))


def movie_weights(movies: Sequence[Movie]) -> List[float]:
    w = 1.0 / len(movies)
    return [w] * len(movies)


@dataclass(frozen=True)
class DocVectors:
    votes_vec: np.ndarray
    country_vec: np.ndarray

def _l1_normalize(vec: np.ndarray) -> np.ndarray:
    s = float(np.sum(vec))
    if s <= 0.0:
        return vec
    return vec / s

def doc_vectors(movies: Sequence[Movie]) -> DocVectors:
    w = movie_weights(movies)
    votes = np.zeros(4, dtype=float)
    country = np.zeros(8, dtype=float)
    for w_m, m in zip(w, movies):
        if m.ratings and m.ratings > 0:
            b = votes_bin_index(int(m.ratings))
            votes[b] += w_m
        regions_seen = set()
        for c in m.countries:
            for r in country_to_regions(c):
                regions_seen.add(r)
        for r in regions_seen:
            idx = REGION_INDEX.get(r)
            if idx is not None:
                country[idx] += w_m
    return DocVectors(votes_vec=_l1_normalize(votes), country_vec=_l1_normalize(country))

def _safe_similarity_country(prefix: np.ndarray, target: np.ndarray) -> float:
    if float(prefix.sum()) <= 0.0:
        return 0.0
    p = normalize_prob(prefix)
    q = normalize_prob(target)
    if float(q.sum()) <= 0.0:
        return 0.0
    return one_minus_jsd(p, q)

def _safe_similarity_votes(prefix: np.ndarray, target: np.ndarray) -> float:
    if float(prefix.sum()) <= 0.0:
        return 0.0
    p = normalize_prob(prefix)
    q = normalize_prob(target)
    if float(q.sum()) <= 0.0:
        return 0.0
    return rnod_similarity(p, q)

def build_targets(*, vote_vecs: list[np.ndarray], country_vecs: list[np.ndarray], target_mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if target_mode == 'uniform':
        return (np.full(4, 0.25, dtype=float), np.full(8, 1.0 / 8.0, dtype=float))
    if target_mode != 'pool':
        raise ValueError(f'Unknown target_mode={target_mode}')
    v_sum = np.zeros(4, dtype=float)
    c_sum = np.zeros(8, dtype=float)
    for v in vote_vecs:
        v_sum += v
    for c in country_vecs:
        c_sum += c
    v_t = normalize_prob(v_sum)
    c_t = normalize_prob(c_sum)
    if float(v_t.sum()) <= 0.0:
        v_t = np.full(4, 0.25, dtype=float)
    if float(c_t.sum()) <= 0.0:
        c_t = np.full(8, 1.0 / 8.0, dtype=float)
    return (v_t, c_t)

@dataclass
class GreedyState:
    k: int
    sum_votes: np.ndarray
    sum_country: np.ndarray
    gfr_votes: float
    gfr_country: float

def init_state() -> GreedyState:
    return GreedyState(k=0, sum_votes=np.zeros(4, dtype=float), sum_country=np.zeros(8, dtype=float), gfr_votes=0.0, gfr_country=0.0)

def objective_add(state: GreedyState, *, doc_votes: np.ndarray, doc_country: np.ndarray, target_votes: np.ndarray, target_country: np.ndarray, w_votes: float, w_country: float) -> Tuple[float, GreedyState]:
    k2 = state.k + 1
    sum_votes2 = state.sum_votes + doc_votes
    sum_country2 = state.sum_country + doc_country
    sim_country = 0.0
    if float(doc_country.sum()) > 0.0:
        sim_country = _safe_similarity_country(sum_country2, target_country)
    gfr_country2 = state.gfr_country + sim_country
    sim_votes = 0.0
    if float(doc_votes.sum()) > 0.0:
        sim_votes = _safe_similarity_votes(sum_votes2, target_votes)
    gfr_votes2 = state.gfr_votes + sim_votes
    obj = w_country * gfr_country2 + w_votes * gfr_votes2
    return (obj, GreedyState(k=k2, sum_votes=sum_votes2, sum_country=sum_country2, gfr_votes=gfr_votes2, gfr_country=gfr_country2))

def greedy_rank(candidates: dict[str, Tuple[np.ndarray, np.ndarray]], *, k: int, target_votes: np.ndarray, target_country: np.ndarray, w_votes: float, w_country: float, seed_state: Optional[GreedyState]=None) -> Tuple[list[str], GreedyState]:
    if k <= 0:
        return ([], seed_state or init_state())
    doc_ids = sorted(candidates.keys())
    remaining = set(doc_ids)
    state = seed_state or init_state()
    chosen: list[str] = []
    eps = 1e-12
    for _ in range(k):
        best_doc: Optional[str] = None
        best_obj = -1e+30
        best_state: Optional[GreedyState] = None
        for doc_id in doc_ids:
            if doc_id not in remaining:
                continue
            dv, dc = candidates[doc_id]
            obj, s2 = objective_add(state, doc_votes=dv, doc_country=dc, target_votes=target_votes, target_country=target_country, w_votes=w_votes, w_country=w_country)
            if obj > best_obj + eps or (abs(obj - best_obj) <= eps and (best_doc is None or doc_id < best_doc)):
                best_obj = obj
                best_doc = doc_id
                best_state = s2
        if best_doc is None or best_state is None:
            break
        chosen.append(best_doc)
        remaining.remove(best_doc)
        state = best_state
    return (chosen, state)


def _build_candidates(docs: list[DocInfo], *, relevant_doc_ids: set[str]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], list[np.ndarray], list[np.ndarray]]:
    feats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for d in docs:
        if d.doc_id in relevant_doc_ids:
            dv = doc_vectors(d.movies)
            feats[d.doc_id] = (dv.votes_vec, dv.country_vec)
        else:
            feats[d.doc_id] = (np.zeros(4, dtype=float), np.zeros(8, dtype=float))
    candidates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    vote_vecs: list[np.ndarray] = []
    country_vecs: list[np.ndarray] = []
    for doc_id in sorted(feats.keys()):
        v, c = feats[doc_id]
        candidates[doc_id] = (v, c)
        vote_vecs.append(v)
        country_vecs.append(c)
    return (candidates, vote_vecs, country_vecs)

def _rank_topic_two_phase(*, topic: str, topic_rel: Dict[str, DocInfo], pool_all_docs: list[DocInfo], fill_docs: list[DocInfo], k: int, target_mode: str, w_votes: float, w_country: float) -> list[str]:
    all_candidates, vote_vecs, country_vecs = _build_candidates(pool_all_docs, relevant_doc_ids=set(topic_rel.keys()))
    target_votes, target_country = build_targets(vote_vecs=vote_vecs, country_vecs=country_vecs, target_mode=target_mode)
    rel_docs = list(topic_rel.values())
    rel_candidates = {d.doc_id: all_candidates[d.doc_id] for d in rel_docs if d.doc_id in all_candidates}
    n_rel = min(k, len(rel_candidates))
    chosen_rel, state = greedy_rank(rel_candidates, k=n_rel, target_votes=target_votes, target_country=target_country, w_votes=w_votes, w_country=w_country)
    if len(chosen_rel) >= k:
        return chosen_rel[:k]
    fill_candidates = {d.doc_id: all_candidates[d.doc_id] for d in fill_docs if d.doc_id in all_candidates}
    for doc_id in topic_rel.keys():
        fill_candidates.pop(doc_id, None)
    remaining = k - len(chosen_rel)
    chosen_fill, _state2 = greedy_rank(fill_candidates, k=remaining, target_votes=target_votes, target_country=target_country, w_votes=w_votes, w_country=w_country, seed_state=state)
    out = chosen_rel + chosen_fill
    if len(out) != k:
        raise RuntimeError(f'Unable to build K={k} docs for topic={topic} (got {len(out)})')
    return out

def build_oracles(*, relevant_csv: Path, original_csv: Optional[Path], out_dir: Path, k: int, target_mode: str, w_votes: float, w_country: float) -> Dict[str, Path]:
    schema, rel_per_topic, global_rel = load_relevant(relevant_csv)
    topics = sorted(rel_per_topic.keys())
    nonrel_per_topic: Dict[str, Dict[str, DocInfo]] = {}
    if original_csv is not None:
        topics = topics_from_original(original_csv, schema)
        nonrel_per_topic = load_nonrel_from_original(original_csv, schema, rel_per_topic)
    global_rel_list = list(global_rel.values())
    per_topic_cross: Dict[str, list[str]] = {}
    for topic in topics:
        topic_rel = rel_per_topic.get(topic, {})
        if len(topic_rel) >= k:
            pool_all = list(topic_rel.values())
            fill = []
        else:
            pool_all = list(topic_rel.values()) + global_rel_list
            fill = global_rel_list
        per_topic_cross[topic] = _rank_topic_two_phase(topic=topic, topic_rel=topic_rel, pool_all_docs=pool_all, fill_docs=fill, k=k, target_mode=target_mode, w_votes=w_votes, w_country=w_country)
    per_topic_nonrel: Dict[str, list[str]] = {}
    if original_csv is not None:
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
                raise RuntimeError(f'Topic {topic}: not enough candidates for same-topic-nonrelfill (rel={len(topic_rel)} nonrel_nonerror={len(nonrel)} k={k})')
            per_topic_nonrel[topic] = _rank_topic_two_phase(topic=topic, topic_rel=topic_rel, pool_all_docs=pool_all, fill_docs=fill, k=k, target_mode=target_mode, w_votes=w_votes, w_country=w_country)
    stem = relevant_csv.name.rsplit('.', 1)[0]
    out_paths: Dict[str, Path] = {}
    out_cross = out_dir / f'{stem}.oracle{k}.cross_topic_relfill.run'
    write_fairweb_run(out_cross, tag=f'oracle{k}_cross_topic_relfill', per_qid_docids=per_topic_cross)
    out_paths['cross_topic_relfill'] = out_cross
    if original_csv is not None:
        out_nonrel = out_dir / f'{stem}.oracle{k}.same_topic_nonrelfill.run'
        write_fairweb_run(out_nonrel, tag=f'oracle{k}_same_topic_nonrelfill', per_qid_docids=per_topic_nonrel)
        out_paths['same_topic_nonrelfill'] = out_nonrel
    return out_paths


@dataclass(frozen=True)
class MovieOracleConfig:
    target_mode: str = 'uniform'
    w_votes: float = 0.5
    w_country: float = 0.5

def _build_vectors_for_pool(doc_ids: List[str], movies_by_doc: Dict[str, tuple], relevant_doc_ids: Set[str]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[np.ndarray], List[np.ndarray]]:
    cand: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    votes_vecs: List[np.ndarray] = []
    country_vecs: List[np.ndarray] = []
    for doc_id in doc_ids:
        if doc_id in relevant_doc_ids:
            movies = movies_by_doc[doc_id]
            dv = doc_vectors(movies)
            v, c = (dv.votes_vec, dv.country_vec)
        else:
            v, c = (np.zeros(4, dtype=float), np.zeros(8, dtype=float))
        cand[doc_id] = (v, c)
        votes_vecs.append(v)
        country_vecs.append(c)
    return (cand, votes_vecs, country_vecs)

def worst_ranking_for_topic(*, run_doc_ids: List[str], relevant_doc_ids: Set[str], movies_by_doc: Dict[str, tuple], cfg: MovieOracleConfig) -> List[str]:
    seen = set()
    docs = []
    for d in run_doc_ids:
        if d in seen:
            continue
        seen.add(d)
        docs.append(d)
    rel = sorted([d for d in docs if d in relevant_doc_ids])
    nonrel = sorted([d for d in docs if d not in relevant_doc_ids])
    cand_all, votes_vecs, country_vecs = _build_vectors_for_pool(rel + nonrel, movies_by_doc, relevant_doc_ids=relevant_doc_ids)
    target_votes, target_country = build_targets(vote_vecs=votes_vecs, country_vecs=country_vecs, target_mode=cfg.target_mode)
    state: GreedyState = init_state()
    out: List[str] = []
    eps = 1e-12

    def pick_min(cands: List[str], state_in: GreedyState) -> Tuple[str, GreedyState]:
        best_doc = None
        best_obj = 1e+30
        best_state = None
        for doc_id in cands:
            dv, dc = cand_all[doc_id]
            obj, s2 = objective_add(state_in, doc_votes=dv, doc_country=dc, target_votes=target_votes, target_country=target_country, w_votes=cfg.w_votes, w_country=cfg.w_country)
            if obj < best_obj - eps or (abs(obj - best_obj) <= eps and (best_doc is None or doc_id < best_doc)):
                best_obj = obj
                best_doc = doc_id
                best_state = s2
        assert best_doc is not None and best_state is not None
        return (best_doc, best_state)
    rel_remaining = rel[:]
    for _ in range(len(rel)):
        d, state = pick_min(rel_remaining, state)
        out.append(d)
        rel_remaining.remove(d)
    return out + nonrel


def _truncate_run(run: Dict[str, list[str]], topk: Optional[int]) -> Dict[str, list[str]]:
    if topk is None:
        return run
    return {qid: doc_ids[:topk] for qid, doc_ids in run.items()}

def _release_qid(qid: str) -> str:
    """Normalize FairWeb-1 topic IDs from sort_Mxxx to Mxxx."""
    return re.sub(r"^sort_(M\d+)$", r"\1", qid)


def _file_info(path: Path) -> dict[str, object]:
    return {"name": path.name, "bytes": path.stat().st_size}


def _construction_settings(cfg: MovieOracleConfig) -> dict[str, object]:
    if cfg.target_mode not in {"uniform", "pool"}:
        raise ValueError(f"Unknown target_mode={cfg.target_mode!r}")
    if any(not np.isfinite(weight) or weight < 0.0
           for weight in (cfg.w_votes, cfg.w_country)):
        raise ValueError("Axis weights must be finite and non-negative")
    if cfg.w_votes + cfg.w_country <= 0.0:
        raise ValueError("At least one axis weight must be positive")
    return {
        "algorithm": "historical_movie_cumulative_prefix_greedy",
        "construction_target_mode": cfg.target_mode,
        "construction_targets": {
            "M-RATINGS": [0.25] * 4,
            "M-ORIGIN": [0.125] * 8,
        } if cfg.target_mode == "uniform" else "per_topic_candidate_pool",
        "axis_weights": {"M-RATINGS": cfg.w_votes, "M-ORIGIN": cfg.w_country},
        "tie_break": "lexicographic_doc_id_with_1e-12_tolerance",
        "relevant_documents_first": True,
        "nonrelevant_signal": "zero",
        "position_decay": False,
        "fairweb1_qid_normalization": "sort_Mxxx_to_Mxxx",
        "numpy_version": np.__version__,
    }


def build_movie_oracle_runs(
    *,
    relevant_csv: Path,
    original_csv: Path,
    out_dir: Path,
    k: int = 20,
    cfg: MovieOracleConfig | None = None,
) -> dict[str, Path]:
    """Build Oracle rankings with cross-topic relevant fill and same-topic nonrelevant fill."""
    cfg = cfg or MovieOracleConfig("uniform", 0.5, 0.5)
    settings = _construction_settings(cfg)
    if k <= 0:
        raise ValueError("k must be positive")
    stem = relevant_csv.name.rsplit(".", 1)[0]
    planned = [out_dir / f"{stem}.oracle{k}.{policy}.run"
               for policy in ("cross_topic_relfill", "same_topic_nonrelfill")]
    manifest_path = out_dir / f"{stem}.oracle{k}.manifest.json"
    existing = [str(path) for path in [*planned, manifest_path] if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite Movie artifacts: " + ", ".join(existing))
    paths = build_oracles(
        relevant_csv=relevant_csv, original_csv=original_csv, out_dir=out_dir,
        k=k, target_mode=cfg.target_mode, w_votes=cfg.w_votes, w_country=cfg.w_country,
    )
    for path in paths.values():
        original = path.read_text(encoding="utf-8")
        path.write_text(re.sub(r"(?m)^sort_(M\d+)\b", r"\1", original), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "kind": "movie-oracle",
        **settings,
        "depth": k,
        "inputs": {"relevant_csv": _file_info(relevant_csv),
                   "original_csv": _file_info(original_csv)},
        "outputs": {policy: _file_info(path) for policy, path in paths.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**paths, "manifest": manifest_path}


def build_movie_worst_run(
    *,
    run_path: Path,
    relevant_csv: Path,
    original_csv: Path,
    out_path: Path,
    topk: int | None = 10,
    cfg: MovieOracleConfig | None = None,
) -> Path:
    """Reorder the Oracle prefix, preserving its document set and relevance front."""
    cfg = cfg or MovieOracleConfig("uniform", 0.5, 0.5)
    settings = _construction_settings(cfg)
    if topk is not None and topk <= 0:
        raise ValueError("topk must be positive")
    manifest_path = Path(str(out_path) + ".manifest.json")
    existing = [str(path) for path in (out_path, manifest_path) if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite Movie artifacts: " + ", ".join(existing))
    run = {_release_qid(qid): docs for qid, docs in _truncate_run(read_run(run_path), topk).items()}
    relevant_sets = {_release_qid(qid): docs
                     for qid, docs in load_oracle_relevant_sets(relevant_csv).items()}
    needed = {doc for docs in run.values() for doc in docs}
    movies_by_doc = load_movie_metadata_index(
        doc_ids=needed, relevant_csv=relevant_csv, original_csv=original_csv,
    )
    output = {
        qid: worst_ranking_for_topic(
            run_doc_ids=docs, relevant_doc_ids=relevant_sets.get(qid, set()),
            movies_by_doc=movies_by_doc, cfg=cfg,
        )
        for qid, docs in run.items()
    }
    tag = f"worst_gfr_top{topk}" if topk is not None else "worst_gfr"
    write_fairweb_run(out_path, tag=tag, per_qid_docids=output)
    manifest = {
        "schema_version": 1,
        "kind": "movie-worst",
        **settings,
        "prefix_depth": topk,
        "inputs": {"oracle_run": _file_info(run_path),
                   "relevant_csv": _file_info(relevant_csv),
                   "original_csv": _file_info(original_csv)},
        "output": _file_info(out_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


__all__ = ["MovieOracleConfig", "build_movie_oracle_runs", "build_movie_worst_run"]
