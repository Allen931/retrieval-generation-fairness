"""Export readable dataset, score-transfer, and run-ordering summaries."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import pandas as pd


DISPLAY_COLUMNS = {
    "table1_datasets": [
        "paper_row",
        "dataset",
        "dataset_display",
        "topic_type",
        "topics",
        "participant_runs",
        "controlled_run_pairs",
        "paper_display"
    ],
    "table3_rq1_setting_results": [
        "paper_row",
        "dataset",
        "dataset_display",
        "topic_type",
        "attribute_id",
        "mean_retrieval",
        "mean_generation",
        "mean_retrieval_minus_generation",
        "topics_with_positive_gap",
        "topics",
        "generator_rho_median",
        "generator_rho_min",
        "generator_rho_max",
        "paper_display"
    ],
    "table4_rq2_participant_ordering": [
        "paper_row",
        "dataset",
        "dataset_display",
        "topic_type",
        "attribute_id",
        "participant_runs",
        "eligible_run_pairs",
        "generators_with_reversals",
        "generators",
        "kendall_tau_median",
        "kendall_tau_min",
        "kendall_tau_max",
        "reversal_rate_percent_median",
        "reversal_rate_percent_min",
        "reversal_rate_percent_max",
        "paper_display"
    ]
}


def _number(value: str) -> float | str:
    return "NA" if value == "NA" else float(value)


def _count_range(values: Any) -> int | str:
    values = sorted(set(int(value) for value in values))
    return values[0] if len(values) == 1 else f"{values[0]}-{values[-1]}"


DATASET_ORDER = (
    ("FairWeb-1", "Movie"),
    ("FairWeb-1", "Researcher"),
    ("FairWeb-2", "Movie"),
    ("FairWeb-2", "Researcher"),
    ("TREC21", "TREC"),
    ("TREC22", "TREC"),
)


def _common(index: int, dataset: str, topic_type: str) -> dict[str, Any]:
    return {
        "paper_row": index,
        "dataset": dataset,
        "dataset_display": {
            "TREC21": "Fair Ranking 2021",
            "TREC22": "Fair Ranking 2022",
        }.get(dataset, dataset),
        "topic_type": topic_type,
    }


def _display(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def write_display_tables(
    native: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Export rounded dataset, score-transfer, and run-ordering summaries."""
    from retrieval_generation_fairness.analysis.results import (
        repository_path,
    )

    summaries = {name: tables[name].sort_values("condition_order") for name in ("rq1_setting_descriptive", "rq2_setting_descriptive")}
    expected_conditions = summaries["rq1_setting_descriptive"]["condition_id"].tolist()
    participant = native.loc[native["cohort"] == "participant"]
    controlled = native.loc[native["cohort"].isin(["oracle", "worst"])]
    table1 = []
    present = set(zip(native["dataset"], native["topic_type"]))
    dataset_order = [key for key in DATASET_ORDER if key in present] + sorted(present - set(DATASET_ORDER))
    for index, (dataset, topic_type) in enumerate(dataset_order, start=1):
        frame = participant.loc[
            (participant["dataset"] == dataset)
            & (participant["topic_type"] == topic_type)
        ]
        control = controlled.loc[
            (controlled["dataset"] == dataset)
            & (controlled["topic_type"] == topic_type)
        ]
        topics = int(frame["qid"].nunique()) if not frame.empty else int(control["qid"].nunique())
        runs = int(frame["run"].nunique())
        pairs = sum(set(group["cohort"]) == {"oracle", "worst"} for _, group in control.groupby("construction", dropna=False))
        table1.append({
            **_common(index, dataset, topic_type),
            "topics": topics,
            "participant_runs": runs,
            "controlled_run_pairs": pairs,
            "paper_display": f"{topics} | {runs} | {pairs}",
        })

    table2 = []
    for index, row in enumerate(
        summaries["rq1_setting_descriptive"].itertuples(index=False), start=1
    ):
        retrieval, generation, gap, rho, low, high = map(_display, (
            row.retrieval_mean, row.generation_mean, row.gap_mean,
            row.rho_median, row.rho_min, row.rho_max,
        ))
        positive, topics = int(row.positive_topic_gaps), int(row.topics)
        table2.append({
            **_common(index, row.dataset, row.topic_type),
            "attribute_id": row.attribute,
            "mean_retrieval": _number(retrieval),
            "mean_generation": _number(generation),
            "mean_retrieval_minus_generation": _number(gap),
            "topics_with_positive_gap": positive,
            "topics": topics,
            "generator_rho_median": _number(rho),
            "generator_rho_min": _number(low),
            "generator_rho_max": _number(high),
            "paper_display": (
                f"{retrieval} | {generation} | {gap} | {positive}/{topics} | "
                f"{rho} [{low}, {high}]"
            ),
        })

    cases = tables["rq2_reversal_cases"]
    if cases.duplicated(["condition_id", "model"]).any():
        raise AssertionError("Duplicate condition/model reversal case")
    if set(cases["condition_id"]) != set(expected_conditions):
        raise AssertionError("Reversal case setting inventory differs")
    table3 = []
    for index, row in enumerate(
        summaries["rq2_setting_descriptive"].itertuples(index=False), start=1
    ):
        condition_cases = cases.loc[cases["condition_id"] == row.condition_id]
        eligible = condition_cases["eligible_pairs"].unique()
        if len(condition_cases) != int(row.generator_cases):
            raise AssertionError(f"{row.condition_id}: generator case count differs")
        tau, tau_low, tau_high = map(_display, (
            row.kendall_tau_b_median, row.kendall_tau_b_min, row.kendall_tau_b_max,
        ))
        rate, rate_low, rate_high = (
            _display(100.0 * value, 1) for value in (
                row.reversal_rate_median, row.reversal_rate_min,
                row.reversal_rate_max,
            )
        )
        runs = _count_range(condition_cases["participant_runs"])
        pairs = _count_range(eligible)
        positive, generators = int(row.cases_with_reversal), int(row.generator_cases)
        table3.append({
            **_common(index, row.dataset, row.topic_type),
            "attribute_id": row.attribute,
            "participant_runs": runs,
            "eligible_run_pairs": pairs,
            "generators_with_reversals": positive,
            "generators": generators,
            "kendall_tau_median": _number(tau),
            "kendall_tau_min": _number(tau_low),
            "kendall_tau_max": _number(tau_high),
            "reversal_rate_percent_median": _number(rate),
            "reversal_rate_percent_min": _number(rate_low),
            "reversal_rate_percent_max": _number(rate_high),
            "paper_display": (
                f"{runs} | {pairs} | {positive}/{generators} | "
                f"{tau} [{tau_low}, {tau_high}] | {rate} [{rate_low}, {rate_high}]"
            ),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, rows in zip(DISPLAY_COLUMNS, (table1, table2, table3), strict=True):
        path = output_dir / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=DISPLAY_COLUMNS[name])
            writer.writeheader()
            writer.writerows(rows)
        outputs[name] = {
            "path": repository_path(path),
            "rows": len(rows),
        }
    return outputs
