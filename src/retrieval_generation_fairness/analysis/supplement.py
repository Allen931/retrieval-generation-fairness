"""Per-model score bars and retrieval-to-generation run rankings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from retrieval_generation_fairness.analysis import results

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SETTING_KEYS = [
    "condition_id", "condition_order", "dataset", "topic_type", "attribute", "metric"
]
TABLE_KEYS = {
    "model_run_means": ["condition_id", "model", "run"],
    "run_ranks": ["condition_id", "run"],
    "participant_model_means": ["condition_id", "model"],
}


def build_supplement_tables(analysis: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build model means and run rankings from per-topic scores."""
    policies = set(analysis["citation_policy"])
    if len(policies) != 1 or not policies.issubset(results.CITATION_POLICIES):
        raise ValueError("Supplement tables require one citation policy at a time")
    # Compare the same topics and models within each plotted run population.
    data = analysis.copy()
    data["rank_scope"] = np.where(data["cohort"].eq("participant"), "participant", "oracle_worst")
    for key, frame in data.groupby(["condition_id", "rank_scope"], sort=False):
        topic_sets = frame.groupby(["model", "run"])["qid"].agg(frozenset)
        model_sets = frame.groupby("run")["model"].agg(frozenset)
        if topic_sets.nunique() != 1 or model_sets.nunique() != 1:
            raise ValueError(f"Runs and models have different coverage: {key}")

    run_keys = SETTING_KEYS + ["run", "cohort", "construction", "citation_policy", "rank_scope"]
    model_runs = data.groupby(
        run_keys + ["model", "model_order"], as_index=False, sort=False,
    ).agg(
        retrieval=("retrieval", "mean"), generation=("generation", "mean"),
        topics=("qid", "nunique"), topic_rows=("qid", "size"),
    ).sort_values(["condition_order", "cohort", "run", "model_order"]).reset_index(drop=True)
    if not model_runs["topics"].eq(model_runs["topic_rows"]).all():
        raise ValueError("A model/run/setting contains duplicate topics")

    # topic mean within each model, then equal model mean.
    ranks = model_runs.groupby(run_keys, as_index=False, sort=False).agg(
        retrieval=("retrieval", "mean"), generation=("generation", "mean"),
        models=("model", "nunique"), topics=("topics", "first"),
    ).sort_values(["condition_order", "cohort", "run"], kind="stable").reset_index(drop=True)
    for stage in ("retrieval", "generation"):
        ranks[f"{stage}_rank"] = ranks.groupby(["condition_id", "rank_scope"])[stage].rank(
            method="first", ascending=False,
        ).astype(int)
    ranks["rank_delta"] = ranks["generation_rank"] - ranks["retrieval_rank"]
    ranks["run_label"] = [_run_label(row) for row in ranks.itertuples(index=False)]

    # one flat mean of participant topic/run rows per model.
    participant = data.loc[data["cohort"].eq("participant")]
    models = participant.groupby(
        SETTING_KEYS + ["model", "model_order", "citation_policy"], as_index=False, sort=False,
    ).agg(
        retrieval=("retrieval", "mean"), generation=("generation", "mean"),
        runs=("run", "nunique"), topics=("qid", "nunique"), topic_run_rows=("qid", "size"),
    ).sort_values(["condition_order", "model_order"]).reset_index(drop=True)
    models["model_label"] = models["model"].map(results.official_model_label)
    tables = {"model_run_means": model_runs, "run_ranks": ranks, "participant_model_means": models}
    for name, frame in tables.items():
        if frame.duplicated(TABLE_KEYS[name]).any():
            raise ValueError(f"Duplicate chart rows: {name}")
        frame["attribute_display"] = frame["attribute"].map(results.display_attribute)
    return tables


def _run_label(row: Any) -> str:
    """Keep official participant names and explicit control constructions."""
    if row.cohort != "participant":
        label = "Oracle" if row.cohort == "oracle" else "Worst Oracle"
        construction = row.construction or "linear"
        return f"{label} ({construction})"
    text = str(row.run)
    prefix = str(row.dataset).lower().replace("-", "") + "_participant_"
    if not text.startswith(prefix):
        return text
    text = text[len(prefix):]
    if text.startswith("org_ws_run_"):
        _, _, _, method, _, field = text.split("_")
        return f"ORG-WS-run.{method}.{field.upper()}"
    text = re.sub(r"_[mry]$", "", text)
    if text.startswith("rmit_ir_"):
        return "rmit_ir-" + text[len("rmit_ir_"):].upper().replace("_", "-")
    if text.startswith("udinfo_"):
        return "UDinfo-" + text[len("udinfo_"):].upper().replace("_", "-")
    return text.upper().replace("_", "-")


def _save(figure: plt.Figure, output: Path, stem: str, *, caption: str, table: str, rows: int) -> dict[str, Any]:
    results.paper_style.record_render_audit(output / f"{stem}.png", figure)
    audit = results.paper_style.render_audit(output / f"{stem}.png")
    if audit and (audit["text_outside_canvas_count"] or audit["text_overlap_count"]):
        raise AssertionError(f"Chart text layout failed: {stem}: {audit}")
    record = results.save_figure(figure, output, stem)
    record.update({
        "pdf": f"figures/{stem}.pdf", "png": f"figures/{stem}.png",
        "caption": caption, "accessibility_description": caption,
        "data_table": table, "rows": rows, "text_layout": audit,
    })
    return record


def _metric_label(row: pd.Series) -> str:
    """Name the native metric or the two equally weighted components."""
    if not str(row["attribute"]).startswith("GF_"):
        return str(row["metric"])
    components = {
        "Movie": ("RATINGS (GF-RNOD@10)", "ORIGIN (GF-JSD@10)"),
        "Researcher": ("HINDEX (GF-RNOD@10)", "PRONOUN (GF-JSD@10)"),
        "TREC": ("PAGE-GEO (GF-JSD@10)", "GENDER (GF-JSD@10)"),
    }
    left, right = components[str(row["topic_type"])]
    return f"Composition = [{left} + {right}] / 2 (equal weights)"


def _plot_bars(frame: pd.DataFrame, output: Path, slug: str) -> dict[str, Any]:
    frame = frame.sort_values("model_order")
    first = frame.iloc[0]
    figure, axis = plt.subplots(figsize=(7.0, 4.0))
    positions = np.arange(len(frame))
    width = .34
    colors = results.paper_style.COLORS
    axis.bar(positions - width / 2, frame["retrieval"], width, label="Retrieval", color=colors["blue"])
    axis.bar(positions + width / 2, frame["generation"], width, label="Generation", color=colors["orange"])
    labels = [f"{results.model_family(model).replace(' ', chr(10))}\n{results.model_size(model)}" if model in results.MODEL_DISPLAY
              else results.official_model_label(model) for model in frame["model"]]
    axis.set_xticks(positions, labels, fontsize=6.5)
    metric = _metric_label(first)
    axis.set_ylabel("Mean Composition" if metric.startswith("Composition") else f"Mean {metric}", fontsize=8)
    axis.set_ylim(0, max(.455, float(frame[["retrieval", "generation"]].max().max()) * 1.27))
    axis.set_yticks([tick for tick in axis.get_yticks() if 0 <= tick <= axis.get_ylim()[1]])
    axis.set_title(results.display_setting(first).replace("\n", " · ") + " · Participant runs", fontsize=9, pad=10)
    axis.grid(axis="y", color=colors["grid"], linewidth=.4, zorder=0)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    results.paper_style.style_spines(axis)
    axis.legend(loc="upper right", frameon=False, fontsize=7)
    figure.subplots_adjust(left=.09, right=.98, bottom=.28, top=.90)
    results.add_metric_note(figure, metric_lines=[f"Metric: {metric}"], citation_policy=str(first["citation_policy"]))
    caption = (
        "Retrieval and generation GF@10 for each model, averaged over participant topic/run rows. "
        "The paired bars use the same topics and runs; higher values are fairer."
    )
    if metric in {"ERR@10", "iRBU@10"}:
        caption = (
            f"Retrieval and generation {metric} for each model, averaged over participant topic/run rows. "
            "The paired bars use the same topics and runs; higher values indicate greater ranked relevance."
        )
    return _save(figure, output, f"{slug}__model_bars", caption=caption, table="participant_model_means", rows=len(frame))


def _plot_ranks(frame: pd.DataFrame, output: Path, slug: str) -> dict[str, Any]:
    first = frame.iloc[0]
    count = len(frame)
    figure, axis = plt.subplots(figsize=(7.0, max(2.8, .19 * count + 1.15)))
    colors = results.paper_style.COLORS
    axis.set(xlim=(-.85, 1.85), ylim=(count + .6, .4))
    axis.set_xticks([0, 1], ["Retrieval rank", "Generation rank"], fontsize=8)
    axis.set_yticks([])
    axis.tick_params(axis="x", length=0, pad=8)
    for row in frame.itertuples(index=False):
        color = colors["blue"] if row.rank_delta < 0 else colors["orange"] if row.rank_delta > 0 else colors["gray"]
        axis.plot([0, 1], [row.retrieval_rank, row.generation_rank], color=color, lw=.9, alpha=.88)
        axis.scatter([0, 1], [row.retrieval_rank, row.generation_rank], color=color, s=12, zorder=3)
        label = row.run_label.replace(" (", "\n(") if row.cohort != "participant" else row.run_label
        axis.text(-.08, row.retrieval_rank, f"{label}  {row.retrieval_rank}", ha="right", va="center", fontsize=6.5)
        axis.text(1.08, row.generation_rank, f"{row.generation_rank}  {label}", ha="left", va="center", fontsize=6.5)
    scope = "Participant runs" if first["rank_scope"] == "participant" else "Oracle / Worst runs"
    axis.set_title(results.display_setting(first).replace("\n", " · ") + " · " + scope, fontsize=9, pad=14)
    axis.spines[["top", "right", "left"]].set_visible(False)
    results.paper_style.style_spines(axis)
    figure.subplots_adjust(left=.015, right=.985, bottom=.19 if count <= 4 else .10, top=.83 if count <= 4 else .90)
    results.add_metric_note(figure, metric_lines=[f"Metric: {_metric_label(first)}"], citation_policy=str(first["citation_policy"]))
    caption = (
        "Each line connects the same run's retrieval and generation ranks. Scores are averaged over topics "
        "within each model, then equally over models. Higher scores rank first; exact ties use stable "
        "cohort/run order for display. Blue lines move up, orange lines move down, and gray lines stay in place."
    )
    return _save(figure, output, f"{slug}__{first['rank_scope']}_ranks", caption=caption, table="run_ranks", rows=count)


def render_supplement(
    analysis: pd.DataFrame, *, source_bundle: Path, output_dir: Path,
) -> dict[str, Any]:
    """Write the figure-facing CSVs and per-setting bar/rank plots."""
    source_bundle = Path(source_bundle).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    tables = build_supplement_tables(analysis)
    is_utility = set(analysis["metric"]).issubset({"ERR@10", "iRBU@10"})
    staging = output_dir.parent / f".{output_dir.name}.building"
    staging.mkdir(parents=True, exist_ok=False)
    (staging / "data").mkdir()
    table_manifest = {}
    for name, frame in tables.items():
        path = staging / "data" / f"{name}.csv"
        if is_utility:
            frame = frame.drop(columns=["attribute", "attribute_display"])
        frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        table_manifest[name] = {"path": f"data/{name}.csv", "rows": len(frame), "keys": TABLE_KEYS[name]}
    results.paper_style.configure_matplotlib()
    figures = []
    settings = analysis.sort_values("condition_order")[SETTING_KEYS].drop_duplicates()
    for setting in settings.itertuples(index=False):
        slug = re.sub(r"[^a-z0-9]+", "_", f"{setting.dataset}_{setting.topic_type}_{results.display_attribute(setting.attribute)}".lower()).strip("_")
        bars = tables["participant_model_means"].loc[lambda frame: frame["condition_id"].eq(setting.condition_id)]
        if not bars.empty:
            figures.append(_plot_bars(bars, staging / "figures", slug))
        ranks = tables["run_ranks"].loc[lambda frame: frame["condition_id"].eq(setting.condition_id)]
        for _, group in ranks.groupby("rank_scope", sort=True):
            figures.append(_plot_ranks(group, staging / "figures", slug))
    manifest = {
        "schema_version": 1,
        "source": {"filename": source_bundle.name},
        "parameters": {
            "citation_policy": str(analysis["citation_policy"].iloc[0]), "cutoff": 10,
            "composition": "equal native-attribute mean on aligned observation keys before aggregation",
            "run_ranks": "topic mean within model/run, then equal model mean",
            "model_bars": "flat participant topic/run mean within model",
            "display_ties": "stable cohort/run order, descending rank(method=first)",
            "dpi": results.paper_style.PAPER_DPI,
        },
        "data_tables": table_manifest, "figures": figures,
    }
    if is_utility:
        del manifest["parameters"]["composition"]
        manifest["parameters"]["metrics"] = ["ERR@10", "iRBU@10"]
    (staging / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    staging.rename(output_dir)
    return manifest
