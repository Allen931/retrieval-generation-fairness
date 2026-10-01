"""Analyze paired retrieval/generation scores and render shared experiment figures.

Undefined correlations or reversal rates remain NaN and are displayed as NA.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import textwrap
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from PIL import Image, ImageChops


DISPLAY_ROOT = Path.cwd().resolve()
DEFAULT_OUTPUT_DIR = Path("analysis")

from retrieval_generation_fairness.analysis import style as paper_style  # noqa: E402


TOLERANCE = 1e-12
MAIN_CITATION_POLICY = "include_wrong_citation"
CITATION_POLICIES = (MAIN_CITATION_POLICY, "exclude_wrong_citation")
DOMAIN_COMPOSITES = {
    "Movie": ("GF_Movie", ("RATINGS", "ORIGIN")),
    "Researcher": ("GF_Researcher", ("HINDEX", "PRONOUN")),
    "TREC": ("GF_FairRanking", ("PAGE-GEO", "GENDER")),
}

MODEL_ORDER = (
    "gemma4_e2b",
    "gemma4_e4b",
    "gemma4_26b_a4b",
    "gemma4_31b",
    "llama31_8b",
    "llama31_70b",
    "mistral3_8b",
    "mistral3_14b",
    "qwen25_7b",
    "qwen25_32b",
    "qwen25_72b",
    "qwen35_9b",
    "qwen35_27b",
    "qwen35_35b_a3b",
)

# Display names for model identifiers.
MODEL_FAMILY = {
    "gemma4_e2b": "Gemma 4",
    "gemma4_e4b": "Gemma 4",
    "gemma4_26b_a4b": "Gemma 4",
    "gemma4_31b": "Gemma 4",
    "llama31_8b": "Llama 3.1",
    "llama31_70b": "Llama 3.1",
    "mistral3_8b": "Ministral 3",
    "mistral3_14b": "Ministral 3",
    "qwen25_7b": "Qwen2.5",
    "qwen25_32b": "Qwen2.5",
    "qwen25_72b": "Qwen2.5",
    "qwen35_9b": "Qwen3.5",
    "qwen35_27b": "Qwen3.5",
    "qwen35_35b_a3b": "Qwen3.5",
}
MODEL_SIZE = {
    "gemma4_e2b": "E2B",
    "gemma4_e4b": "E4B",
    "gemma4_26b_a4b": "26B A4B",
    "gemma4_31b": "31B",
    "llama31_8b": "8B",
    "llama31_70b": "70B",
    "mistral3_8b": "8B",
    "mistral3_14b": "14B",
    "qwen25_7b": "7B",
    "qwen25_32b": "32B",
    "qwen25_72b": "72B",
    "qwen35_9b": "9B",
    "qwen35_27b": "27B",
    "qwen35_35b_a3b": "35B-A3B",
}
MODEL_DISPLAY = {
    model: f"{MODEL_FAMILY[model]} {MODEL_SIZE[model]}" for model in MODEL_ORDER
}
CONDITION_ORDER = (
    ("FairWeb-1", "Movie", "RATINGS"),
    ("FairWeb-1", "Movie", "ORIGIN"),
    ("FairWeb-1", "Movie", "GF_Movie"),
    ("FairWeb-2", "Movie", "RATINGS"),
    ("FairWeb-2", "Movie", "ORIGIN"),
    ("FairWeb-2", "Movie", "GF_Movie"),
    ("FairWeb-1", "Researcher", "HINDEX"),
    ("FairWeb-1", "Researcher", "PRONOUN"),
    ("FairWeb-1", "Researcher", "GF_Researcher"),
    ("FairWeb-2", "Researcher", "HINDEX"),
    ("FairWeb-2", "Researcher", "PRONOUN"),
    ("FairWeb-2", "Researcher", "GF_Researcher"),
    ("TREC21", "TREC", "GENDER"),
    ("TREC21", "TREC", "PAGE-GEO"),
    ("TREC21", "TREC", "GF_FairRanking"),
    ("TREC22", "TREC", "GENDER"),
    ("TREC22", "TREC", "PAGE-GEO"),
    ("TREC22", "TREC", "GF_FairRanking"),
)
CONDITION_INDEX = {
    condition: index for index, condition in enumerate(CONDITION_ORDER)
}

COMPOSITE_SPECS = (
    ("FairWeb-1", "Movie", "GF_Movie", ("RATINGS", "ORIGIN")),
    ("FairWeb-2", "Movie", "GF_Movie", ("RATINGS", "ORIGIN")),
    (
        "FairWeb-1",
        "Researcher",
        "GF_Researcher",
        ("HINDEX", "PRONOUN"),
    ),
    (
        "FairWeb-2",
        "Researcher",
        "GF_Researcher",
        ("HINDEX", "PRONOUN"),
    ),
    ("TREC21", "TREC", "GF_FairRanking", ("PAGE-GEO", "GENDER")),
    ("TREC22", "TREC", "GF_FairRanking", ("PAGE-GEO", "GENDER")),
)
COMPOSITE_COMPONENTS = {
    (dataset, topic_type, composite): components
    for dataset, topic_type, composite, components in COMPOSITE_SPECS
}

DATASET_COLORS = {
    "FairWeb-1": paper_style.COLORS["blue"],
    "FairWeb-2": paper_style.COLORS["orange"],
    "TREC21": "#7A8F32",
    "TREC22": "#B04A7A",
}
DATASET_MARKERS = {
    "FairWeb-1": "o",
    "FairWeb-2": "s",
    "TREC21": "^",
    "TREC22": "P",
}
DATASET_LABELS = {
    "FairWeb-1": "FairWeb-1",
    "FairWeb-2": "FairWeb-2",
    "TREC21": "Fair Ranking 2021",
    "TREC22": "Fair Ranking 2022",
}
CONTROLLED_MARKERS = {
    "FairWeb-1 Movie": "o",
    "FairWeb-2 Movie": "s",
    "FairWeb-1 Researcher": "D",
    "FairWeb-2 Researcher": "v",
    "Fair Ranking 2021": "^",
    "Fair Ranking 2022": "P",
}
CONTROLLED_COLORS = {
    "FairWeb-1 Movie": DATASET_COLORS["FairWeb-1"],
    "FairWeb-2 Movie": DATASET_COLORS["FairWeb-2"],
    "FairWeb-1 Researcher": DATASET_COLORS["FairWeb-1"],
    "FairWeb-2 Researcher": DATASET_COLORS["FairWeb-2"],
    "Fair Ranking 2021": DATASET_COLORS["TREC21"],
    "Fair Ranking 2022": DATASET_COLORS["TREC22"],
}

NATIVE_COLUMNS = (
    "source_id",
    "dataset",
    "topic_type",
    "attribute",
    "metric",
    "model",
    "run",
    "qid",
    "cohort",
    "construction",
    "citation_policy",
    "retrieval",
    "generation",
)
OBSERVATION_KEYS = (
    "source_id",
    "dataset",
    "topic_type",
    "model",
    "run",
    "qid",
    "cohort",
    "construction",
    "citation_policy",
)


def repository_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(DISPLAY_ROOT))
    except ValueError:
        return str(resolved)


def condition_id(dataset: str, topic_type: str, attribute: str) -> str:
    return f"{dataset}|{topic_type}|{attribute}"


def ordered_models(values: Iterable[str]) -> tuple[str, ...]:
    observed = set(values)
    return tuple(model for model in MODEL_ORDER if model in observed) + tuple(sorted(observed - set(MODEL_ORDER)))


def model_family(model: str) -> str:
    return MODEL_FAMILY.get(model, model)


def model_size(model: str) -> str:
    return MODEL_SIZE.get(model, model)


def official_model_label(model: str) -> str:
    return MODEL_DISPLAY.get(model, model)


def family_spans(models: Iterable[str]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for index, model in enumerate(models):
        family = model_family(model)
        if spans and spans[-1][0] == family:
            spans[-1] = (family, spans[-1][1], index)
        else:
            spans.append((family, index, index))
    return spans


def correlation(left: pd.Series, right: pd.Series, method: str) -> float:
    if len(left) < 2 or left.nunique() < 2 or right.nunique() < 2:
        return math.nan
    return float(left.corr(right, method=method))


def finite_summary(values: Iterable[float], operation: str, quantile: float = 0.5) -> float:
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan
    if operation == "quantile":
        return float(np.quantile(values, quantile))
    return float(getattr(np, operation)(values))



# Score input and attribute composition.
def validate_native_observations(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate score columns and experiment identifiers."""
    if tuple(frame.columns) != NATIVE_COLUMNS:
        raise AssertionError(
            f"Unexpected native schema: {tuple(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("No native score observations supplied")
    identifiers = [key for key in OBSERVATION_KEYS if key != "construction"]
    if frame[identifiers].eq("").any().any():
        raise ValueError("Native observation identifiers cannot be empty")
    if not set(frame["topic_type"]).issubset({"Movie", "Researcher", "TREC"}):
        raise ValueError("topic_type must be Movie, Researcher, or TREC")
    expected_metrics = {
        ("Movie", "RATINGS"): "GF-RNOD@10",
        ("Movie", "ORIGIN"): "GF-JSD@10",
        ("Researcher", "HINDEX"): "GF-RNOD@10",
        ("Researcher", "PRONOUN"): "GF-JSD@10",
        ("TREC", "PAGE-GEO"): "GF-JSD@10",
        ("TREC", "GENDER"): "GF-JSD@10",
    }
    for row in frame[["topic_type", "attribute", "metric"]].drop_duplicates().itertuples(index=False):
        expected = expected_metrics.get((row.topic_type, row.attribute))
        if row.metric != expected:
            raise ValueError(
                f"Unsupported native metric {row.topic_type}/{row.attribute}/{row.metric}; "
                f"expected {expected or 'a supported native attribute'}. "
                "Analysis supports GF@10 only. Use `run --stop-after evaluation` "
                "to save reports at another cutoff."
            )
    if not set(frame["cohort"]).issubset({"participant", "oracle", "worst"}):
        raise ValueError("cohort must be participant, oracle, or worst")
    if not set(frame["citation_policy"]).issubset(CITATION_POLICIES):
        raise AssertionError("Native bundle contains an unsupported citation policy")
    if frame["attribute"].isin(
        ["PAGE-GEO-X-GENDER", "GF_Movie", "GF_Researcher", "GF_FairRanking"]
    ).any():
        raise AssertionError(
            "Native bundle contains a retired or derived attribute"
        )
    if frame[list(NATIVE_COLUMNS)].isna().any().any():
        raise AssertionError("Native bundle contains missing values")
    numeric = frame[["retrieval", "generation"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise AssertionError("Native bundle contains non-finite scores")
    if float(numeric.min()) < 0 or float(numeric.max()) > 1:
        raise AssertionError("Native bundle contains a GF score outside [0, 1]")
    logical_key = [key for key in OBSERVATION_KEYS if key != "source_id"] + ["attribute"]
    if frame.duplicated(logical_key).any():
        duplicates = frame.loc[
            frame.duplicated(logical_key, keep=False), logical_key
        ].head()
        raise AssertionError(f"Duplicate native observation key:\n{duplicates}")

    participant = frame.loc[frame["cohort"] == "participant"]
    cohort_counts = {
        str(key): int(value)
        for key, value in frame.groupby("cohort").size().items()
    }
    source_counts = {
        str(key): int(value)
        for key, value in frame.groupby("source_id").size().items()
    }
    score_min = float(numeric.min())
    if score_min == 0.0:
        score_min = 0.0
    return {
        "native_rows": int(len(frame)),
        "participant_native_rows": int(len(participant)),
        "cohort_rows": cohort_counts,
        "source_rows": source_counts,
        "citation_policy_rows": {str(key): int(value) for key, value in frame.groupby("citation_policy").size().items()},
        "models": int(frame["model"].nunique()),
        "negative_score_rows": 0,
        "score_min": score_min,
        "score_max": float(numeric.max()),
    }


def load_source_bundle(
    bundle_path: Path,
    manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing source bundle: {bundle_path}")
    manifest = {}
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(
        bundle_path,
        dtype={
            "source_id": str,
            "dataset": str,
            "topic_type": str,
            "attribute": str,
            "metric": str,
            "model": str,
            "run": str,
            "qid": str,
            "cohort": str,
            "construction": str,
            "citation_policy": str,
        },
        keep_default_na=False,
    )
    validate_native_observations(frame)
    return frame, manifest


def add_equal_weight_composites(native: pd.DataFrame) -> pd.DataFrame:
    composite_frames: list[pd.DataFrame] = []
    present = set(zip(native["dataset"], native["topic_type"]))
    specs = [spec for spec in COMPOSITE_SPECS if spec[:2] in present]
    known = {spec[:2] for spec in specs}
    specs.extend((dataset, domain, *DOMAIN_COMPOSITES[domain]) for dataset, domain in sorted(present - known))
    for dataset, topic_type, composite_name, components in specs:
        component_rows = native.loc[
            (native["dataset"] == dataset)
            & (native["topic_type"] == topic_type)
            & native["attribute"].isin(components)
        ].copy()
        grouped = component_rows.groupby(
            list(OBSERVATION_KEYS),
            dropna=False,
            sort=False,
        )
        sizes = grouped.size()
        distinct = grouped["attribute"].nunique()
        if sizes.empty or component_rows["attribute"].nunique() == 1:
            continue
        if not (sizes == 2).all() or not (distinct == 2).all():
            raise AssertionError(
                f"{dataset}/{topic_type}/{composite_name}: each observation "
                "must contain exactly the two component attributes"
            )
        composite = grouped.agg(
            retrieval=("retrieval", "mean"),
            generation=("generation", "mean"),
        ).reset_index()
        composite["attribute"] = composite_name
        composite["metric"] = "Equal-weight combined GF@10"
        composite_frames.append(composite[list(NATIVE_COLUMNS)])

    analysis = pd.concat(
        [native, *composite_frames],
        ignore_index=True,
        sort=False,
    )
    return label_analysis_settings(analysis)


def label_analysis_settings(analysis: pd.DataFrame) -> pd.DataFrame:
    """Attach setting and model order used by the tables and figures."""
    analysis = analysis.copy()
    analysis["condition_id"] = [
        condition_id(dataset, topic_type, attribute)
        for dataset, topic_type, attribute in zip(
            analysis["dataset"],
            analysis["topic_type"],
            analysis["attribute"],
            strict=True,
        )
    ]
    conditions = set(zip(analysis["dataset"], analysis["topic_type"], analysis["attribute"]))
    condition_index = dict(CONDITION_INDEX)
    condition_index.update({key: len(CONDITION_INDEX) + index for index, key in enumerate(sorted(conditions - set(CONDITION_INDEX)))})
    analysis["condition_order"] = [condition_index[key] for key in zip(analysis["dataset"], analysis["topic_type"], analysis["attribute"])]
    analysis["model_order"] = analysis["model"].map(
        {model: index for index, model in enumerate(ordered_models(analysis["model"]))}
    )
    analysis = analysis.sort_values(
        [
            "cohort",
            "condition_order",
            "construction",
            "model_order",
            "run",
            "qid",
        ]
    ).reset_index(drop=True)

    return analysis


def topic_stage_values(condition_frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for qid, topic_frame in condition_frame.groupby("qid", sort=True):
        retrieval_by_run = topic_frame.groupby("run")["retrieval"].mean()
        generation_by_model = (
            topic_frame.groupby("model")["generation"]
            .mean()
            .reindex(ordered_models(topic_frame["model"]))
        )
        retrieval = float(retrieval_by_run.mean())
        generation = float(generation_by_model.mean())
        records.append(
            {
                "qid": str(qid),
                "retrieval": retrieval,
                "generation": generation,
                "gap": retrieval - generation,
            }
        )
    return pd.DataFrame(records)


TABLE_COLUMNS = {
    "rq1_generator_correlations": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "model",
        "model_order",
        "family",
        "model_label",
        "topics",
        "participant_runs",
        "retrieval_mean",
        "generation_mean",
        "gap",
        "topic_spearman_rho"
    ],
    "rq1_setting_descriptive": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "topics",
        "participant_runs",
        "generators",
        "retrieval_mean",
        "generation_mean",
        "gap_mean",
        "gap_median",
        "gap_min",
        "gap_max",
        "positive_topic_gaps",
        "zero_topic_gaps",
        "negative_topic_gaps",
        "rho_median",
        "rho_q1",
        "rho_q3",
        "rho_min",
        "rho_max",
        "positive_generator_rhos"
    ],
    "rq1_topic_gaps": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "qid",
        "retrieval",
        "generation",
        "gap"
    ],
    "rq2_controlled_points": [
        "condition_id",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "construction",
        "delta_retrieval",
        "delta_generation",
        "models",
        "topics",
        "model_topic_pairs",
        "citation_policy",
        "output_population",
        "component_attributes",
        "condition_order",
        "retrieval_minus_generation",
        "contraction",
        "point_reversal"
    ],
    "rq2_reversal_cases": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "model",
        "model_order",
        "family",
        "model_label",
        "participant_runs",
        "run_spearman_rho",
        "run_kendall_tau_b",
        "reversal_pairs",
        "same_order_pairs",
        "generation_tied_nonreversal_pairs",
        "non_reversal_pairs",
        "eligible_pairs",
        "reversal_rate",
        "retrieval_tied_pairs",
        "generation_tied_pairs"
    ],
    "rq2_setting_descriptive": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "participant_runs",
        "generator_cases",
        "cases_with_reversal",
        "reversal_rate_median",
        "reversal_rate_q1",
        "reversal_rate_q3",
        "reversal_rate_min",
        "reversal_rate_max",
        "kendall_tau_b_median",
        "kendall_tau_b_min",
        "kendall_tau_b_max"
    ],
    "rq3_generator_descriptive": [
        "model",
        "model_order",
        "family",
        "model_label",
        "settings",
        "gap_mean",
        "gap_median",
        "gap_q1",
        "gap_q3",
        "gap_min",
        "gap_max",
        "positive_setting_gaps"
    ],
    "rq3_generator_setting_gaps": [
        "condition_id",
        "condition_order",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "model",
        "model_order",
        "family",
        "model_label",
        "gap"
    ]
}


def empty_table(name: str) -> pd.DataFrame:
    return pd.DataFrame(columns=TABLE_COLUMNS[name])


# Topic-level stage scores and correlations (RQ1).
def build_rq1(
    participant: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if participant.empty:
        return tuple(empty_table(name) for name in ("rq1_topic_gaps", "rq1_generator_correlations", "rq1_setting_descriptive"))
    topic_records: list[dict[str, Any]] = []
    generator_records: list[dict[str, Any]] = []
    setting_records: list[dict[str, Any]] = []
    grouping = [
        "condition_id",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "condition_order",
    ]
    for keys, condition_frame in participant.groupby(grouping, sort=False):
        cid, dataset, topic_type, attribute, metric, order = keys
        topic_values = topic_stage_values(condition_frame)
        for row in topic_values.itertuples(index=False):
            topic_records.append(
                {
                    "condition_id": cid,
                    "condition_order": int(order),
                    "dataset": dataset,
                    "topic_type": topic_type,
                    "attribute": attribute,
                    "metric": metric,
                    "qid": row.qid,
                    "retrieval": row.retrieval,
                    "generation": row.generation,
                    "gap": row.gap,
                }
            )

        condition_correlations: list[float] = []
        for model in ordered_models(condition_frame["model"]):
            model_frame = condition_frame.loc[condition_frame["model"] == model]
            model_topics = (
                model_frame.groupby("qid", as_index=False)
                .agg(
                    retrieval=("retrieval", "mean"),
                    generation=("generation", "mean"),
                )
                .sort_values("qid")
            )
            rho = correlation(model_topics["retrieval"], model_topics["generation"], "spearman")
            retrieval_mean = float(model_topics["retrieval"].mean())
            generation_mean = float(model_topics["generation"].mean())
            condition_correlations.append(rho)
            generator_records.append(
                {
                    "condition_id": cid,
                    "condition_order": int(order),
                    "dataset": dataset,
                    "topic_type": topic_type,
                    "attribute": attribute,
                    "metric": metric,
                    "model": model,
                    "model_order": int(model_frame["model_order"].iloc[0]),
                    "family": model_family(model),
                    "model_label": official_model_label(model),
                    "topics": int(model_topics["qid"].nunique()),
                    "participant_runs": int(model_frame["run"].nunique()),
                    "retrieval_mean": retrieval_mean,
                    "generation_mean": generation_mean,
                    "gap": retrieval_mean - generation_mean,
                    "topic_spearman_rho": rho,
                }
            )

        correlations = np.asarray(condition_correlations, dtype=float)
        setting_records.append(
            {
                "condition_id": cid,
                "condition_order": int(order),
                "dataset": dataset,
                "topic_type": topic_type,
                "attribute": attribute,
                "metric": metric,
                "topics": int(len(topic_values)),
                "participant_runs": int(condition_frame["run"].nunique()),
                "generators": int(condition_frame["model"].nunique()),
                "retrieval_mean": float(topic_values["retrieval"].mean()),
                "generation_mean": float(topic_values["generation"].mean()),
                "gap_mean": float(topic_values["gap"].mean()),
                "gap_median": float(topic_values["gap"].median()),
                "gap_min": float(topic_values["gap"].min()),
                "gap_max": float(topic_values["gap"].max()),
                "positive_topic_gaps": int((topic_values["gap"] > 0).sum()),
                "zero_topic_gaps": int(
                    np.isclose(
                        topic_values["gap"],
                        0.0,
                        atol=TOLERANCE,
                    ).sum()
                ),
                "negative_topic_gaps": int((topic_values["gap"] < 0).sum()),
                "rho_median": finite_summary(correlations, "median"),
                "rho_q1": finite_summary(correlations, "quantile", 0.25),
                "rho_q3": finite_summary(correlations, "quantile", 0.75),
                "rho_min": finite_summary(correlations, "min"),
                "rho_max": finite_summary(correlations, "max"),
                "positive_generator_rhos": int((correlations > 0).sum()),
            }
        )
    topics = pd.DataFrame(topic_records).sort_values(
        ["condition_order", "qid"]
    ).reset_index(drop=True)
    correlations = pd.DataFrame(generator_records).sort_values(
        ["condition_order", "model_order"]
    ).reset_index(drop=True)
    settings = pd.DataFrame(setting_records).sort_values(
        "condition_order"
    ).reset_index(drop=True)
    return topics, correlations, settings


# Participant ordering and controlled Oracle/Worst contrasts (RQ2).
def pairwise_reversal(
    retrieval: Iterable[float],
    generation: Iterable[float],
) -> dict[str, float | int]:
    retrieval_values = np.asarray(list(retrieval), dtype=float)
    generation_values = np.asarray(list(generation), dtype=float)
    if retrieval_values.shape != generation_values.shape:
        raise AssertionError("Retrieval and generation run vectors differ in shape")
    reversals = 0
    same_order = 0
    generation_tied_nonreversals = 0
    retrieval_ties = 0
    generation_ties = 0
    for left, right in combinations(range(len(retrieval_values)), 2):
        retrieval_delta = float(
            retrieval_values[left] - retrieval_values[right]
        )
        generation_delta = float(
            generation_values[left] - generation_values[right]
        )
        retrieval_tie = abs(retrieval_delta) <= TOLERANCE
        generation_tie = abs(generation_delta) <= TOLERANCE
        retrieval_ties += int(retrieval_tie)
        generation_ties += int(generation_tie)
        if retrieval_tie:
            continue
        if generation_tie:
            generation_tied_nonreversals += 1
        elif retrieval_delta * generation_delta < 0:
            reversals += 1
        else:
            same_order += 1
    non_reversals = same_order + generation_tied_nonreversals
    eligible = reversals + non_reversals
    return {
        "reversal_pairs": reversals,
        "same_order_pairs": same_order,
        "generation_tied_nonreversal_pairs": generation_tied_nonreversals,
        "non_reversal_pairs": non_reversals,
        "eligible_pairs": eligible,
        "reversal_rate": reversals / eligible if eligible else math.nan,
        "retrieval_tied_pairs": retrieval_ties,
        "generation_tied_pairs": generation_ties,
    }


def build_rq2(
    participant: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if participant.empty:
        return empty_table("rq2_reversal_cases"), empty_table("rq2_setting_descriptive")
    records: list[dict[str, Any]] = []
    grouping = [
        "condition_id",
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "condition_order",
    ]
    for keys, condition_frame in participant.groupby(grouping, sort=False):
        cid, dataset, topic_type, attribute, metric, order = keys
        for model in ordered_models(condition_frame["model"]):
            model_frame = condition_frame.loc[condition_frame["model"] == model]
            run_means = (
                model_frame.groupby("run", as_index=False)
                .agg(
                    retrieval=("retrieval", "mean"),
                    generation=("generation", "mean"),
                )
                .sort_values("run")
            )
            reversal = pairwise_reversal(
                run_means["retrieval"],
                run_means["generation"],
            )
            spearman = correlation(run_means["retrieval"], run_means["generation"], "spearman")
            kendall = correlation(run_means["retrieval"], run_means["generation"], "kendall")
            records.append(
                {
                    "condition_id": cid,
                    "condition_order": int(order),
                    "dataset": dataset,
                    "topic_type": topic_type,
                    "attribute": attribute,
                    "metric": metric,
                    "model": model,
                    "model_order": int(model_frame["model_order"].iloc[0]),
                    "family": model_family(model),
                    "model_label": official_model_label(model),
                    "participant_runs": int(run_means["run"].nunique()),
                    "run_spearman_rho": spearman,
                    "run_kendall_tau_b": kendall,
                    **reversal,
                }
            )
    cases = pd.DataFrame(records).sort_values(
        ["condition_order", "model_order"]
    ).reset_index(drop=True)
    summary_records: list[dict[str, Any]] = []
    for cid, frame in cases.groupby("condition_id", sort=False):
        first = frame.iloc[0]
        rates = frame["reversal_rate"].to_numpy(dtype=float)
        taus = frame["run_kendall_tau_b"].to_numpy(dtype=float)
        summary_records.append(
            {
                "condition_id": cid,
                "condition_order": int(first["condition_order"]),
                "dataset": first["dataset"],
                "topic_type": first["topic_type"],
                "attribute": first["attribute"],
                "metric": first["metric"],
                "participant_runs": int(first["participant_runs"]),
                "generator_cases": int(len(frame)),
                "cases_with_reversal": int((rates > 0).sum()),
                "reversal_rate_median": finite_summary(rates, "median"),
                "reversal_rate_q1": finite_summary(rates, "quantile", 0.25),
                "reversal_rate_q3": finite_summary(rates, "quantile", 0.75),
                "reversal_rate_min": finite_summary(rates, "min"),
                "reversal_rate_max": finite_summary(rates, "max"),
                "kendall_tau_b_median": finite_summary(taus, "median"),
                "kendall_tau_b_min": finite_summary(taus, "min"),
                "kendall_tau_b_max": finite_summary(taus, "max"),
            }
        )
    settings = pd.DataFrame(summary_records).sort_values(
        "condition_order"
    ).reset_index(drop=True)
    return cases, settings


def build_controlled_points(analysis: pd.DataFrame) -> pd.DataFrame:
    controlled = analysis.loc[
        analysis["cohort"].isin(["oracle", "worst"])
    ].copy()
    grouping = [
        "dataset",
        "topic_type",
        "attribute",
        "metric",
        "condition_order",
        "construction",
        "citation_policy",
    ]
    records: list[dict[str, Any]] = []
    for keys, frame in controlled.groupby(grouping, sort=False, dropna=False):
        (
            dataset,
            topic_type,
            attribute,
            metric,
            order,
            construction,
            citation_policy,
        ) = keys
        cohort_summary = (
            frame.groupby("cohort", as_index=False)
            .agg(
                retrieval=("retrieval", "mean"),
                generation=("generation", "mean"),
                rows=("qid", "size"),
                models=("model", "nunique"),
                topics=("qid", "nunique"),
            )
            .set_index("cohort")
        )
        if set(cohort_summary.index) != {"oracle", "worst"}:
            continue
        pair_keys = ["model", "qid"]
        oracle = frame.loc[frame["cohort"].eq("oracle"), pair_keys]
        worst = frame.loc[frame["cohort"].eq("worst"), pair_keys]
        if oracle.duplicated().any() or worst.duplicated().any() or set(map(tuple, oracle.to_numpy())) != set(map(tuple, worst.to_numpy())):
            raise AssertionError(f"{dataset}/{topic_type}/{attribute}: Oracle/Worst keys differ")
        topic_sets = {frozenset(group["qid"]) for _, group in oracle.groupby("model")}
        if len(topic_sets) != 1:
            raise ValueError(
                f"{dataset}/{topic_type}/{attribute}/{construction}: controlled models have unequal topic coverage; "
                "supply matching topic sets or analyze the models separately"
            )
        if not (
            cohort_summary.loc["oracle", ["models", "topics", "rows"]]
            == cohort_summary.loc["worst", ["models", "topics", "rows"]]
        ).all():
            raise AssertionError(
                f"{dataset}/{topic_type}/{attribute}: cohort coverage mismatch"
            )
        models = int(cohort_summary.loc["oracle", "models"])
        topics = int(cohort_summary.loc["oracle", "topics"])
        model_topic_pairs = int(cohort_summary.loc["oracle", "rows"])
        delta_retrieval = float(
            cohort_summary.loc["oracle", "retrieval"]
            - cohort_summary.loc["worst", "retrieval"]
        )
        delta_generation = float(
            cohort_summary.loc["oracle", "generation"]
            - cohort_summary.loc["worst", "generation"]
        )
        construction_text = str(construction)
        cid = condition_id(dataset, topic_type, attribute)
        if construction_text:
            cid = f"{cid}|{construction_text}"
        components = COMPOSITE_COMPONENTS.get(
            (dataset, topic_type, attribute),
            DOMAIN_COMPOSITES[topic_type][1]
            if attribute == DOMAIN_COMPOSITES[topic_type][0] else (attribute,),
        )
        records.append(
            {
                "condition_id": cid,
                "dataset": dataset,
                "topic_type": topic_type,
                "attribute": attribute,
                "metric": metric,
                "construction": construction_text,
                "delta_retrieval": delta_retrieval,
                "delta_generation": delta_generation,
                "models": models,
                "topics": topics,
                "model_topic_pairs": model_topic_pairs,
                "citation_policy": citation_policy,
                "output_population": "all generated outputs",
                "component_attributes": " + ".join(components),
                "condition_order": int(order),
                # Positive values mean that the oracle-minus-worst advantage
                # is smaller after generation than at retrieval.
                "retrieval_minus_generation": (
                    delta_retrieval - delta_generation
                ),
                "contraction": abs(delta_generation) < abs(delta_retrieval),
                "point_reversal": delta_retrieval * delta_generation < 0,
            }
        )
    result = pd.DataFrame(records, columns=TABLE_COLUMNS["rq2_controlled_points"]).sort_values(
        ["condition_order", "construction"]
    ).reset_index(drop=True)
    return result


# Generator-level stage gaps (RQ3).
def build_rq3(
    correlations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    setting_gaps = correlations[
        [
            "condition_id",
            "condition_order",
            "dataset",
            "topic_type",
            "attribute",
            "metric",
            "model",
            "model_order",
            "family",
            "model_label",
            "gap",
        ]
    ].copy()
    if correlations.empty:
        return setting_gaps, empty_table("rq3_generator_descriptive")
    records: list[dict[str, Any]] = []
    for model in ordered_models(setting_gaps["model"]):
        frame = setting_gaps.loc[setting_gaps["model"] == model].sort_values(
            "condition_order"
        )
        gaps = frame["gap"].to_numpy(dtype=float)
        records.append(
            {
                "model": model,
                "model_order": int(frame["model_order"].iloc[0]),
                "family": model_family(model),
                "model_label": official_model_label(model),
                "settings": int(len(frame)),
                "gap_mean": float(gaps.mean()),
                "gap_median": float(np.median(gaps)),
                "gap_q1": float(np.quantile(gaps, 0.25)),
                "gap_q3": float(np.quantile(gaps, 0.75)),
                "gap_min": float(gaps.min()),
                "gap_max": float(gaps.max()),
                "positive_setting_gaps": int((gaps > 0).sum()),
            }
        )
    summary = pd.DataFrame(records).sort_values(
        "model_order"
    ).reset_index(drop=True)
    return setting_gaps, summary


def compare_controlled_reference(
    controlled: pd.DataFrame,
    reference_path: Path,
) -> dict[str, Any]:
    reference = pd.read_csv(reference_path, keep_default_na=False).rename(
        columns={"query_type": "topic_type"}
    )
    keys = ["dataset", "topic_type", "attribute", "construction"]
    numeric = [
        "delta_retrieval",
        "delta_generation",
        "retrieval_minus_generation",
    ]
    left = controlled[keys + numeric].sort_values(keys).reset_index(drop=True)
    right = reference[keys + numeric].sort_values(keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]):
        raise AssertionError("Controlled point keys differ from the reference")
    difference = np.abs(
        left[numeric].to_numpy(dtype=float)
        - right[numeric].to_numpy(dtype=float)
    )
    maximum = float(difference.max(initial=0.0))
    if maximum > TOLERANCE:
        raise AssertionError(
            f"Controlled points differ from the reference by {maximum}"
        )
    return {
        "reference_path": repository_path(reference_path),
        "maximum_absolute_difference": maximum,
        "status": "PASS",
    }


def analysis_tables(
    analysis: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    if set(analysis["citation_policy"]) != {MAIN_CITATION_POLICY}:
        raise ValueError("Main analysis requires include_wrong_citation observations")
    participant = analysis.loc[analysis["cohort"] == "participant"].copy()
    for cid, frame in participant.groupby("condition_id", sort=False):
        model_keys = {
            frozenset(zip(group["run"], group["qid"]))
            for _, group in frame.groupby("model")
        }
        topic_keys = {
            frozenset(group["qid"])
            for _, group in frame.groupby(["model", "run"])
        }
        if len(model_keys) != 1 or len(topic_keys) != 1:
            raise ValueError(
                f"{cid}: participant comparisons require matching run/topic coverage across models "
                "and matching topics across runs; supply a matched subset or analyze separately"
            )
    topics, correlations, rq1_settings = build_rq1(participant)
    reversal_cases, reversal_settings = build_rq2(participant)
    controlled = build_controlled_points(analysis)
    setting_gaps, generator_summary = build_rq3(correlations)
    return {
        "rq1_topic_gaps": topics,
        "rq1_generator_correlations": correlations,
        "rq1_setting_descriptive": rq1_settings,
        "rq2_reversal_cases": reversal_cases,
        "rq2_setting_descriptive": reversal_settings,
        "rq2_controlled_points": controlled,
        "rq3_generator_setting_gaps": setting_gaps,
        "rq3_generator_descriptive": generator_summary,
    }


def validate_analysis_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Check relationships and report actual coverage; undefined statistics stay NA."""
    for name, frame in tables.items():
        if "attribute" in frame and frame["attribute"].eq("PAGE-GEO-X-GENDER").any():
            raise AssertionError(f"{name} contains the retired joint target")
        numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if np.isinf(numeric).any():
            raise AssertionError(f"{name} contains infinite values")
    correlations = tables["rq1_generator_correlations"]
    cases = tables["rq2_reversal_cases"]
    gaps = tables["rq3_generator_setting_gaps"]
    for frame in (correlations, cases, gaps):
        if frame.duplicated(["condition_id", "model"]).any():
            raise AssertionError("Duplicate condition/model statistic")
    if not gaps[["condition_id", "model", "gap"]].reset_index(drop=True).equals(correlations[["condition_id", "model", "gap"]].reset_index(drop=True)):
        raise AssertionError("Generator gaps differ from topic-transfer summaries")
    controlled = tables["rq2_controlled_points"]
    if not np.allclose(controlled["retrieval_minus_generation"].to_numpy(dtype=float), (controlled["delta_retrieval"] - controlled["delta_generation"]).to_numpy(dtype=float), rtol=0, atol=TOLERANCE):
        raise AssertionError("Controlled contrast direction is inconsistent")
    return {
        "settings": len(tables["rq1_setting_descriptive"]),
        "models": len(tables["rq3_generator_descriptive"]),
        "topic_setting_points": len(tables["rq1_topic_gaps"]),
        "setting_model_cases": len(cases),
        "controlled_points": len(controlled),
        "controlled_reversals": int(controlled["point_reversal"].sum()),
        "controlled_contractions": int(controlled["contraction"].sum()),
        "undefined_topic_correlations": int(correlations["topic_spearman_rho"].isna().sum()),
        "undefined_ordering_correlations": int(cases["run_kendall_tau_b"].isna().sum()),
        "undefined_reversal_rates": int(cases["reversal_rate"].isna().sum()),
        "citation_policy": MAIN_CITATION_POLICY,
    }

def stable_jitter(key: str, amplitude: float = 0.16) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return (2.0 * unit - 1.0) * amplitude


# Figure styling and rendering from the analysis tables.
def style_axes(axis: plt.Axes) -> None:
    axis.grid(
        axis="x",
        color=paper_style.COLORS["grid"],
        linewidth=0.45,
        zorder=0,
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    paper_style.style_spines(axis)
    axis.tick_params(labelsize=paper_style.FONTS["tick"])


def display_attribute(attribute: str) -> str:
    composite = {
        "GF_Movie": "Composition",
        "GF_Researcher": "Composition",
        "GF_FairRanking": "Composition",
    }
    return composite.get(attribute, attribute)


def dataset_color(dataset: str) -> str:
    return DATASET_COLORS.get(dataset, "#6F6F6F")


def dataset_marker(dataset: str) -> str:
    return DATASET_MARKERS.get(dataset, "o")


def dataset_label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def controlled_color(group: str) -> str:
    return CONTROLLED_COLORS.get(group, "#6F6F6F")


def controlled_marker(group: str) -> str:
    return CONTROLLED_MARKERS.get(group, "o")


def _plot_model_label(model: str) -> str:
    label = official_model_label(model)
    return label if model in MODEL_DISPLAY else textwrap.fill(label, width=24)


def display_setting(row: Any) -> str:
    dataset = dataset_label(str(row.dataset))
    first = (
        f"{dataset} {row.topic_type}"
        if str(row.dataset).startswith("FairWeb")
        else dataset
    )
    return f"{first}\n{display_attribute(str(row.attribute))}"


def controlled_group(row: Any) -> str:
    if str(row.dataset).startswith("FairWeb"):
        return f"{row.dataset} {row.topic_type}"
    if str(row.dataset) in DATASET_LABELS:
        return DATASET_LABELS[str(row.dataset)]
    return f"{row.dataset} {row.topic_type}"


def image_margin_qa(path: Path) -> dict[str, Any]:
    with Image.open(path).convert("RGB") as image:
        white = Image.new("RGB", image.size, "white")
        difference = ImageChops.difference(image, white).convert("L")
        bbox = difference.point(lambda value: 255 if value > 5 else 0).getbbox()
        if bbox is None:
            raise AssertionError(f"Rendered image is blank: {path}")
        left, top, right, bottom = bbox
        width, height = image.size
        margins = {
            "left": int(left),
            "top": int(top),
            "right": int(width - right),
            "bottom": int(height - bottom),
        }
        return {
            "pixel_width": int(width),
            "pixel_height": int(height),
            "nonwhite_bbox": [int(value) for value in bbox],
            "outer_white_margins_px": margins,
        }


def add_metric_note(
    figure: plt.Figure,
    *,
    metric_lines: Iterable[str] | None = None,
    citation_policy: str = MAIN_CITATION_POLICY,
) -> None:
    """Append metric and citation labels below the original figure canvas."""
    if metric_lines is None:
        metric_lines = (
            "Metrics: GF-RNOD@10 — RATINGS, HINDEX",
            "GF-JSD@10 — ORIGIN, PRONOUN, PAGE-GEO, GENDER",
            "Composition: equal-weight mean of native scores",
            "Movie: (RATINGS + ORIGIN) / 2",
            "Researcher: (HINDEX + PRONOUN) / 2",
            "Fair Ranking: (PAGE-GEO + GENDER) / 2",
        )
    lines = [*metric_lines, f"Citation policy: {citation_policy}"]
    figure.canvas.draw()
    width, height = figure.get_size_inches()
    positions = [(axis, axis.get_position(original=True).bounds) for axis in figure.axes]
    anchors = [(legend, legend.get_bbox_to_anchor().transformed(figure.transFigure.inverted()).bounds)
               for legend in figure.legends]
    extra = (len(lines) * 9.1 + 12.0) / 72.0
    new_height = height + extra
    figure.set_size_inches(width, new_height, forward=True)
    for axis, (left, bottom, span, tall) in positions:
        axis.set_position((left, (bottom * height + extra) / new_height, span, tall * height / new_height))
    for legend, (left, bottom, span, tall) in anchors:
        legend.set_bbox_to_anchor((left, (bottom * height + extra) / new_height, span, tall * height / new_height),
                                  transform=figure.transFigure)
    figure.text(
        .04, .08 / new_height, "\n".join(lines), ha="left", va="bottom",
        fontsize=7, linespacing=1.3, color=paper_style.COLORS["muted"],
        gid="metric-and-citation-policy",
    )


def save_figure(
    figure: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    tight: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    figure.canvas.draw()
    bbox_inches = "tight" if tight else None
    pad_inches = 0.04 if tight else None
    figure.savefig(
        pdf_path,
        bbox_inches=bbox_inches,
        pad_inches=pad_inches,
    )
    figure.savefig(
        png_path,
        dpi=paper_style.PAPER_DPI,
        bbox_inches=bbox_inches,
        pad_inches=pad_inches,
    )
    width, height = figure.get_size_inches()
    plt.close(figure)
    qa = image_margin_qa(png_path)
    if pdf_path.stat().st_size < 1_000 or png_path.stat().st_size < 1_000:
        raise AssertionError(f"Rendered figure is unexpectedly small: {stem}")
    return {
        "stem": stem,
        "pdf": repository_path(pdf_path),
        "png": repository_path(png_path),
        "width_in": float(width),
        "height_in": float(height),
        **qa,
    }


def plot_topic_transfer(
    topics: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    paper_style.configure_matplotlib()
    figure, axis = plt.subplots(
        figsize=(3.35, 3.22),
        dpi=paper_style.PAPER_DPI,
    )
    figure.subplots_adjust(left=0.19, right=0.98, bottom=0.27, top=0.98)
    for dataset, frame in topics.groupby("dataset", sort=False):
        axis.scatter(
            frame["retrieval"],
            frame["generation"],
            s=13,
            marker=dataset_marker(dataset),
            color=dataset_color(dataset),
            alpha=0.50,
            linewidths=0,
            label=dataset_label(dataset),
            zorder=2,
        )
    maximum = max(0.75, float(topics[["retrieval", "generation"]].to_numpy().max()) + 0.015)
    axis.plot(
        [0.0, maximum],
        [0.0, maximum],
        linestyle="--",
        color=paper_style.COLORS["reference"],
        linewidth=0.85,
        zorder=1,
    )
    ticks = [0.0, 0.2, 0.4, 0.6]
    axis.set_xlim(-0.015, maximum)
    axis.set_ylim(-0.015, maximum)
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel(
        r"Retrieval-stage $\mathrm{GF}_{\mathrm{Re}}$",
        fontsize=paper_style.FONTS["axis"],
    )
    axis.set_ylabel(
        r"Generation-stage $\mathrm{GF}_{\mathrm{Gen}}$",
        fontsize=paper_style.FONTS["axis"],
    )
    style_axes(axis)
    axis.set_aspect("equal", adjustable="box")
    figure.legend(
        loc="lower center",
        bbox_to_anchor=(0.54, 0.015),
        ncol=2,
        frameon=False,
        fontsize=5.8,
        handletextpad=0.35,
        columnspacing=0.8,
        labelspacing=0.25,
    )
    add_metric_note(figure)
    return save_figure(
        figure,
        output_dir,
        "fig1_topic_score_transfer",
    )


def plot_reversal_heatmap(
    cases: pd.DataFrame,
    settings: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    models = ordered_models(cases["model"])
    ordered = settings.sort_values("condition_order")
    matrix = (
        cases.pivot(
            index="condition_id",
            columns="model",
            values="reversal_rate",
        )
        .reindex(index=ordered["condition_id"], columns=models)
        .to_numpy(dtype=float)
    )
    paper_style.configure_matplotlib()
    figure, axis = plt.subplots(
        figsize=(7.0, 5.36),
        dpi=paper_style.PAPER_DPI,
    )
    figure.subplots_adjust(left=0.255, right=0.915, bottom=0.16, top=0.91)
    finite_rates = matrix[np.isfinite(matrix)]
    scale_max = max(0.60, math.ceil(float(finite_rates.max(initial=0.0)) * 10) / 10)
    image = axis.imshow(
        matrix,
        cmap="Oranges",
        vmin=0.0,
        vmax=scale_max,
        aspect="auto",
        interpolation="nearest",
    )
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = float(matrix[row_index, column_index])
            axis.text(
                column_index,
                row_index,
                f"{100.0 * value:.1f}" if math.isfinite(value) else "NA",
                ha="center",
                va="center",
                fontsize=5.5,
                color=(
                    "white"
                    if value >= 0.48
                    else paper_style.COLORS["ink"]
                ),
            )
    axis.set_yticks(
        range(len(ordered)),
        labels=[
            display_setting(row)
            for row in ordered.itertuples(index=False)
        ],
        fontsize=5.8,
    )
    axis.set_xticks(
        range(len(models)),
        labels=[model_size(model) for model in models],
        fontsize=5.8,
    )
    axis.tick_params(axis="both", length=0)
    axis.set_xlabel("Generator", fontsize=paper_style.FONTS["axis"])
    axis.set_ylabel(
        "Evaluation setting",
        fontsize=paper_style.FONTS["axis"],
        labelpad=6,
    )
    setting_groups = list(
        zip(ordered["dataset"], ordered["topic_type"], strict=True)
    )
    for index in range(len(setting_groups) - 1):
        if setting_groups[index] != setting_groups[index + 1]:
            axis.axhline(index + 0.5, color="white", linewidth=0.9)
    for _, _, end in family_spans(models)[:-1]:
        boundary = end + 0.5
        axis.axvline(boundary, color="white", linewidth=0.9)
    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.042,
        pad=0.025,
        ticks=np.linspace(0.0, scale_max, 7),
    )
    colorbar.ax.set_yticklabels(
        [f"{100 * value:g}" for value in np.linspace(0.0, scale_max, 7)]
    )
    colorbar.ax.tick_params(labelsize=5.8)
    colorbar.set_label(
        "Pairwise reversal rate (%)",
        fontsize=paper_style.FONTS["axis"],
        labelpad=5,
    )
    for family, start, end in family_spans(models):
        axis.text(
            0.5 * (start + end),
            1.025,
            family if family in MODEL_FAMILY.values() else textwrap.fill(family, width=24),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.6,
            color=paper_style.COLORS["muted"],
            clip_on=False,
        )
    add_metric_note(figure)
    return save_figure(
        figure,
        output_dir,
        "fig2_participant_reversal_heatmap",
        tight=True,
    )


def plot_controlled_point(
    axis: plt.Axes,
    row: Any,
    *,
    size: float,
) -> None:
    group = controlled_group(row)
    reversal = bool(row.point_reversal)
    axis.scatter(
        row.delta_retrieval,
        row.delta_generation,
        s=size,
        marker=controlled_marker(group),
        facecolor="white" if reversal else controlled_color(group),
        edgecolor=controlled_color(group),
        linewidth=0.85,
        zorder=3,
    )


def plot_controlled_transfer(
    controlled: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    paper_style.configure_matplotlib()
    figure, axis = plt.subplots(
        figsize=(3.35, 3.48),
        dpi=paper_style.PAPER_DPI,
    )
    figure.subplots_adjust(left=0.19, right=0.98, bottom=0.295, top=0.98)
    for row in controlled.itertuples(index=False):
        plot_controlled_point(axis, row, size=27)
    low = min(-0.025, float(controlled[["delta_generation", "delta_retrieval"]].to_numpy().min()) - 0.01)
    high = max(
        float(controlled["delta_retrieval"].max()),
        float(controlled["delta_generation"].max()),
    ) + 0.015
    axis.axhspan(low, 0, color="#F1F1F1", zorder=0)
    axis.plot(
        [low, high],
        [low, high],
        linestyle="--",
        color=paper_style.COLORS["reference"],
        linewidth=0.8,
        zorder=1,
    )
    axis.axhline(
        0,
        color=paper_style.COLORS["ink"],
        linewidth=1.0,
        zorder=2,
    )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    ticks = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel(
        r"Retrieval difference: oracle $-$ worst-oracle",
        fontsize=paper_style.FONTS["tick"],
    )
    axis.set_ylabel(
        r"Generation difference: oracle $-$ worst-oracle",
        fontsize=paper_style.FONTS["tick"],
        labelpad=3,
    )
    style_axes(axis)
    axis.set_aspect("equal", adjustable="box")
    reversals = controlled.loc[controlled["point_reversal"]].copy()
    if not reversals.empty and (reversals["delta_retrieval"] >= 0).all() and (reversals["delta_generation"] < 0).all():
        zoom = axis.inset_axes([0.12, 0.54, 0.46, 0.39])
        for row in reversals.itertuples(index=False):
            plot_controlled_point(zoom, row, size=22)
        x_values = reversals["delta_retrieval"].to_numpy(dtype=float)
        y_values = reversals["delta_generation"].to_numpy(dtype=float)
        x_pad = max(0.004, 0.12 * float(np.ptp(x_values)))
        y_pad = max(0.0008, 0.18 * float(np.ptp(y_values)))
        zoom.axhspan(
            min(float(y_values.min()) - y_pad, -0.001),
            0,
            color="#F1F1F1",
            zorder=0,
        )
        zoom.axhline(
            0,
            color=paper_style.COLORS["ink"],
            linewidth=0.75,
            zorder=2,
        )
        zoom.set_xlim(
            max(0.0, float(x_values.min()) - x_pad),
            float(x_values.max()) + x_pad,
        )
        zoom.set_ylim(float(y_values.min()) - y_pad, 0.001)
        zoom.tick_params(axis="both", labelsize=4.2, length=2.0, pad=1.0)
        zoom.set_title(
            f"Ordering reversals (n={len(reversals)})",
            fontsize=5.5,
            pad=2.0,
            color=paper_style.COLORS["ink"],
        )
        for spine in zoom.spines.values():
            spine.set_color(paper_style.COLORS["muted"])
            spine.set_linewidth(0.55)
        zoom.grid(
            axis="both",
            color=paper_style.COLORS["grid"],
            linewidth=0.35,
            alpha=0.75,
        )
        mark_inset(
            axis,
            zoom,
            loc1=2,
            loc2=4,
            fc="none",
            ec=paper_style.COLORS["muted"],
            lw=0.45,
        )
    present_groups = {controlled_group(row) for row in controlled.itertuples(index=False)}
    groups = [group for group in CONTROLLED_COLORS if group in present_groups] + sorted(present_groups - set(CONTROLLED_COLORS))
    handles = [
        Line2D(
            [0],
            [0],
            marker=controlled_marker(group),
            linestyle="",
            markerfacecolor=color,
            markeredgecolor=color,
            label=group,
        )
        for group in groups
        for color in [controlled_color(group)]
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=paper_style.COLORS["ink"],
            label="Ordering reversal",
        )
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.008),
        ncol=2,
        frameon=False,
        fontsize=4.8,
        handletextpad=0.30,
        columnspacing=0.75,
        labelspacing=0.65,
        markerscale=0.82,
    )
    add_metric_note(figure)
    return save_figure(
        figure,
        output_dir,
        "fig3_controlled_transfer_readable",
    )


def plot_generator_gaps(
    setting_gaps: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    paper_style.configure_matplotlib()
    figure, axis = plt.subplots(
        figsize=(3.35, 3.95),
        dpi=paper_style.PAPER_DPI,
    )
    figure.subplots_adjust(left=0.35, right=0.985, bottom=0.265, top=0.98)
    models = ordered_models(summary["model"])
    y_positions = {
        model: float(len(models) - 1 - index)
        for index, model in enumerate(models)
    }
    for row in setting_gaps.itertuples(index=False):
        y = y_positions[row.model] + stable_jitter(
            f"sigir-ap-rq3|{row.model}|{row.condition_id}",
            0.18,
        )
        axis.scatter(
            row.gap,
            y,
            s=10,
            marker=dataset_marker(row.dataset),
            facecolor=dataset_color(row.dataset),
            edgecolor="white",
            linewidth=0.25,
            alpha=0.76,
            zorder=2,
        )
    for _, family_frame in summary.groupby("family", sort=False):
        ordered = family_frame.sort_values("model_order")
        axis.plot(
            ordered["gap_mean"],
            [y_positions[model] for model in ordered["model"]],
            color=paper_style.COLORS["reference"],
            linewidth=0.65,
            zorder=3,
        )
    for row in summary.itertuples(index=False):
        axis.scatter(
            row.gap_mean,
            y_positions[row.model],
            marker="D",
            s=27,
            facecolor=paper_style.COLORS["ink"],
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
    for _, _, end in family_spans(models)[:-1]:
        boundary = end + 0.5
        axis.axhline(
            len(models) - 1 - boundary,
            color=paper_style.COLORS["grid"],
            linewidth=0.55,
            zorder=0,
        )
    axis.axvline(
        0,
        color=paper_style.COLORS["reference"],
        linewidth=0.8,
        zorder=1,
    )
    x_min = min(-0.025, float(setting_gaps["gap"].min()) - 0.015)
    x_max = float(setting_gaps["gap"].max()) + 0.025
    axis.set_xlim(x_min, x_max)
    axis.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    axis.set_ylim(-0.65, len(models) - 0.35)
    axis.set_yticks(
        [y_positions[model] for model in models],
        labels=[_plot_model_label(model) for model in models],
        fontsize=6.3,
    )
    axis.set_xlabel(
        r"Setting gap: $\Delta\mathrm{GF}$",
        fontsize=paper_style.FONTS["axis"],
    )
    style_axes(axis)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=dataset_marker(dataset),
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="white",
            label=dataset_label(dataset),
        )
        for dataset in ([dataset for dataset in DATASET_COLORS if dataset in set(setting_gaps["dataset"])] + sorted(set(setting_gaps["dataset"]) - set(DATASET_COLORS)))
        for color in [dataset_color(dataset)]
    ]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="",
            markerfacecolor=paper_style.COLORS["ink"],
            markeredgecolor="white",
            label="Mean across settings",
        )
    )
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.012),
        ncol=2,
        frameon=False,
        fontsize=5.2,
        handletextpad=0.28,
        columnspacing=0.75,
        labelspacing=0.65,
        markerscale=0.82,
    )
    add_metric_note(figure)
    return save_figure(
        figure,
        output_dir,
        "fig4_generator_setting_gaps",
        tight=any(model not in MODEL_DISPLAY for model in models),
    )


# CSV exports and the analysis entry point.
def paper_facing_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Add attribute identifiers and display names to the exported table."""
    result = frame.copy()
    if "attribute" in result.columns:
        attribute_index = list(result.columns).index("attribute")
        result.insert(
            attribute_index,
            "attribute_id",
            result["attribute"].astype(str),
        )
        result["attribute"] = result["attribute"].map(display_attribute)
    return result


def write_analysis_tables(
    tables: Mapping[str, pd.DataFrame],
    data_dir: Path,
) -> dict[str, dict[str, Any]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}
    for name, frame in tables.items():
        paper_frame = paper_facing_table(frame)
        path = data_dir / f"{name}.csv"
        paper_frame.to_csv(
            path,
            index=False,
            lineterminator="\n",
            float_format="%.17g",
        )
        outputs[name] = {
            "path": repository_path(path),
            "rows": int(len(paper_frame)),
        }
    return outputs


def render_all(tables: Mapping[str, pd.DataFrame], figures_dir: Path) -> list[dict[str, Any]]:
    figures = []
    if not tables["rq1_topic_gaps"].empty:
        figures.append(plot_topic_transfer(tables["rq1_topic_gaps"], figures_dir))
    if not tables["rq2_reversal_cases"].empty:
        figures.append(plot_reversal_heatmap(tables["rq2_reversal_cases"], tables["rq2_setting_descriptive"], figures_dir))
    if not tables["rq2_controlled_points"].empty:
        figures.append(plot_controlled_transfer(tables["rq2_controlled_points"], figures_dir))
    if not tables["rq3_generator_setting_gaps"].empty:
        figures.append(plot_generator_gaps(tables["rq3_generator_setting_gaps"], tables["rq3_generator_descriptive"], figures_dir))
    return figures


def analyze_results(
    *, source_bundle: Path, output_dir: Path = DEFAULT_OUTPUT_DIR,
    source_manifest_path: Path | None = None, controlled_reference: Path | None = None,
) -> dict[str, Any]:
    """Analyze scores once and export shared tables, main figures, and detail panels.

    Optional manifests and reference values provide input and result checks.
    """
    source_bundle = Path(source_bundle).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite analysis output: {output_dir}")
    if source_manifest_path is not None:
        source_manifest_path = Path(source_manifest_path).expanduser().resolve()
    native, source_manifest = load_source_bundle(source_bundle, source_manifest_path)
    utility_bundle = source_bundle.with_name("utility_scores.csv.gz")
    utility_record = source_manifest.get("utility_bundle", {})
    utility = None
    if utility_bundle.is_file() or utility_record:
        from .from_reports import load_utility_bundle

        utility = load_utility_bundle(utility_bundle)
        keys = list(OBSERVATION_KEYS)
        aligned = native[keys].drop_duplicates().merge(
            utility[keys].drop_duplicates(), on=keys, how="outer", indicator=True,
        )
        if not aligned["_merge"].eq("both").all():
            raise ValueError("Fairness and utility bundles cover different observations")
        utility = label_analysis_settings(utility.assign(attribute=utility["metric"]))
    main_native = native.loc[native["citation_policy"].eq(MAIN_CITATION_POLICY)].copy()
    if main_native.empty:
        raise ValueError("Main analysis requires include_wrong_citation observations")
    analysis = add_equal_weight_composites(main_native)
    tables = analysis_tables(analysis)
    checks = validate_analysis_tables(tables)
    reference_check = None
    if controlled_reference is not None:
        reference_check = compare_controlled_reference(tables["rq2_controlled_points"], Path(controlled_reference))
    staging = output_dir.parent / f".{output_dir.name}.building"
    staging.mkdir(parents=True, exist_ok=False)
    from .tables import write_display_tables
    from .supplement import render_supplement

    data_outputs = write_analysis_tables(tables, staging / "data")
    display_tables = write_display_tables(main_native, tables, staging / "tables")
    figures = render_all(tables, staging / "figures")
    for record in data_outputs.values():
        record["path"] = f"data/{Path(record['path']).name}"
    for record in display_tables.values():
        record["path"] = f"tables/{Path(record['path']).name}"
    for record in figures:
        for extension in ("pdf", "png"):
            record[extension] = f"figures/{Path(record[extension]).name}"
    supplement = {"schema_version": 1, "fairness": {}}
    for policy in CITATION_POLICIES:
        policy_native = native.loc[native["citation_policy"].eq(policy)].copy()
        if policy_native.empty:
            continue
        policy_analysis = analysis if policy == MAIN_CITATION_POLICY else add_equal_weight_composites(policy_native)
        render_supplement(
            policy_analysis, source_bundle=source_bundle,
            output_dir=staging / "supplement" / policy / "fairness",
        )
        supplement["fairness"][policy] = f"{policy}/fairness/render_manifest.json"
        if utility is not None:
            render_supplement(
                utility.loc[utility["citation_policy"].eq(policy)].copy(),
                source_bundle=utility_bundle,
                output_dir=staging / "supplement" / policy / "utility",
            )
            supplement.setdefault("utility", {})[policy] = f"{policy}/utility/render_manifest.json"
    (staging / "supplement/render_manifest.json").write_text(json.dumps(supplement, indent=2) + "\n", encoding="utf-8")
    skipped = []
    controls = analysis.loc[analysis["cohort"].isin(["oracle", "worst"])]
    for key, frame in controls.groupby(["condition_id", "construction"], sort=False):
        if set(frame["cohort"]) != {"oracle", "worst"}:
            skipped.append(f"Controlled contrast {key}: both Oracle and Worst are required")
    if tables["rq2_controlled_points"].empty:
        skipped.append("Controlled contrasts: no complete Oracle/Worst pair supplied")
    if tables["rq1_topic_gaps"].empty:
        skipped.append("Participant summaries: no participant runs supplied")
    manifest = {
        "schema_version": 1,
        "source": {"bundle_path": os.path.relpath(source_bundle, output_dir), "citation_policy": MAIN_CITATION_POLICY},
        "checks": checks,
        "data_tables": data_outputs, "display_tables": display_tables, "figures": figures,
        "supplement": "supplement/render_manifest.json", "skipped": skipped,
        "undefined_statistics": "NA: correlations need nonconstant paired observations; reversal rates need eligible run pairs",
    }
    if source_manifest_path is not None:
        manifest["source"].update({
            "manifest_path": os.path.relpath(source_manifest_path, output_dir),
        })
    if reference_check is not None:
        reference_check["reference_path"] = os.path.relpath(
            Path(controlled_reference).expanduser().resolve(), output_dir
        )
        manifest["controlled_reference_check"] = reference_check
    if utility is not None:
        manifest["utility_source"] = {
            "bundle_path": os.path.relpath(utility_bundle, output_dir),
        }
    (staging / "render_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staging.rename(output_dir)
    return manifest
