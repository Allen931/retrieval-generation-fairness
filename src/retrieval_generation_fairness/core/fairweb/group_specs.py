"""NTCIREVAL attribute specifications and target distributions for Movie and Researcher."""

from __future__ import annotations

from retrieval_generation_fairness.core.evaluation.fair_ranking import FairRankingAttributeSpec
from retrieval_generation_fairness.core.fairweb.movie_groups import (
    DEFAULT_ORIGIN_GOLD,
    DEFAULT_POPULARITY_GOLD,
    ORIGIN_BUCKETS,
    POPULARITY_BUCKETS,
)

HINDEX_BUCKETS = ("hindex_lt10", "hindex_10_29", "hindex_30_49", "hindex_ge50")
GENDER_BUCKETS = ("he", "she", "other")
DEFAULT_HINDEX_GOLD = (0.25, 0.25, 0.25, 0.25)
DEFAULT_GENDER_GOLD = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


FAIRWEB_GROUP_ATTRIBUTE_SPECS: tuple[FairRankingAttributeSpec, ...] = (
    FairRankingAttributeSpec(
        name="M-RATINGS",
        groups=POPULARITY_BUCKETS,
        fallback_gold_distribution=DEFAULT_POPULARITY_GOLD,
        preferred_fairness_metrics=("GF-NMD", "GF-RNOD"),
    ),
    FairRankingAttributeSpec(
        name="M-ORIGIN",
        groups=ORIGIN_BUCKETS,
        fallback_gold_distribution=DEFAULT_ORIGIN_GOLD,
        preferred_fairness_metrics=("GF-JSD",),
    ),
    FairRankingAttributeSpec(
        name="R-HINDEX",
        groups=HINDEX_BUCKETS,
        fallback_gold_distribution=DEFAULT_HINDEX_GOLD,
        preferred_fairness_metrics=("GF-NMD", "GF-RNOD"),
    ),
    FairRankingAttributeSpec(
        name="R-GENDER",
        groups=GENDER_BUCKETS,
        fallback_gold_distribution=DEFAULT_GENDER_GOLD,
        preferred_fairness_metrics=("GF-JSD",),
    ),
)


__all__ = [
    "DEFAULT_GENDER_GOLD",
    "DEFAULT_HINDEX_GOLD",
    "FAIRWEB_GROUP_ATTRIBUTE_SPECS",
    "GENDER_BUCKETS",
    "HINDEX_BUCKETS",
]
