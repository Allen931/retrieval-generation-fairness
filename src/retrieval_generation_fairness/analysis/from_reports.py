"""Collect Metric@10 scores from evaluation reports listed in a manifest.

Relative report paths resolve against the reports manifest.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from retrieval_generation_fairness.analysis.results import (
    CITATION_POLICIES,
    MAIN_CITATION_POLICY,
    NATIVE_COLUMNS,
    validate_native_observations,
)
FAIRWEB_METRICS = {
    "Movie": {
        "ratings_GF_RNOD": ("RATINGS", "GF-RNOD@10"),
        "origin_GF_JSD": ("ORIGIN", "GF-JSD@10"),
    },
    "Researcher": {
        "hindex_GF_RNOD": ("HINDEX", "GF-RNOD@10"),
        "gender_GF_JSD": ("PRONOUN", "GF-JSD@10"),
    },
}
TREC_AXES = {
    "TREC-GENDER": "GENDER",
    "TREC-PAGE-GEO": "PAGE-GEO",
}
GENERATION_STAGES = {
    MAIN_CITATION_POLICY: "generation_entity_relevance",
    "exclude_wrong_citation": "generation",
}
UTILITY_METRICS = ("ERR@10", "iRBU@10")
UTILITY_COLUMNS = tuple(column for column in NATIVE_COLUMNS if column != "attribute")


def _write_native_bundle(frame: pd.DataFrame, bundle_path: Path) -> None:
    with bundle_path.open("wb") as raw_stream:
        with gzip.GzipFile(
            filename=bundle_path.name.removesuffix(".gz"),
            mode="wb",
            fileobj=raw_stream,
            compresslevel=9,
            mtime=0,
        ) as gzip_stream:
            with io.TextIOWrapper(
                gzip_stream, encoding="utf-8", newline=""
            ) as text_stream:
                frame.to_csv(
                    text_stream,
                    index=False,
                    lineterminator="\n",
                    float_format="%.17g",
                )


_IDENTITY_COLUMNS = ("dataset", "topic_type", "model", "run", "cohort", "construction")
_DOMAIN_TYPES = {"movie": "Movie", "researcher": "Researcher", "trec": "TREC"}


def _metadata(record: Mapping[str, Any]) -> dict[str, str]:
    raw = record.get("metadata")
    if not isinstance(raw, Mapping):
        raise ValueError("Each report entry requires a metadata object")
    topic_type = raw.get("topic_type") or _DOMAIN_TYPES.get(str(raw.get("domain", "")))
    meta = {column: str(raw.get(column, "")) for column in _IDENTITY_COLUMNS}
    meta["topic_type"] = str(topic_type or "")
    if not meta["cohort"]:
        meta["cohort"] = "participant"
    if any(not meta[column] for column in _IDENTITY_COLUMNS[:-1]):
        raise ValueError(f"Incomplete report metadata: {meta}")
    return meta


def _source_id(meta: Mapping[str, str]) -> str:
    if meta["topic_type"] == "Movie":
        return "movie"
    if meta["topic_type"] == "Researcher":
        if meta["cohort"] != "participant":
            return "researcher_controlled"
        return {
            "FairWeb-1": "researcher_fw1_participant",
            "FairWeb-2": "researcher_fw2_participant",
        }.get(meta["dataset"], "researcher_participant")
    if meta["topic_type"] == "TREC":
        return (
            "trec_participant" if meta["cohort"] == "participant"
            else "trec_controlled"
        )
    raise ValueError(f"Unsupported topic_type: {meta['topic_type']}")


def _require_metric10(
    report_dir: Path, topic_type: str, *,
    generation_stages: tuple[str, ...] = ("generation_entity_relevance",),
) -> None:
    """Check cutoff evidence before assigning @10 to unsuffixed report columns."""
    guidance = (
        "Analysis supports Metric@10 only. Use `run --stop-after evaluation` "
        "to save reports at another cutoff."
    )
    reporter, axes = {
        "Movie": ("fairweb_movie", ("M-RATINGS", "M-ORIGIN")),
        "Researcher": ("fairweb_researcher", ("R-HINDEX", "R-GENDER")),
        "TREC": ("trec_fair_ranking", ("TREC-PAGE-GEO", "TREC-GENDER")),
    }[topic_type]
    configured = None
    manifest_path = report_dir / "evaluation_manifest.json"
    if not manifest_path.is_file():
        manifest_path = report_dir.parent / "evaluation_manifest.json"
    native_dir = report_dir
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bound_dir = manifest.get("report_dir")
        if bound_dir and (manifest_path.parent / str(bound_dir)).resolve() != report_dir:
            raise ValueError(f"Evaluation manifest points to another report: {manifest_path}")
        if manifest.get("diagnostics_dir"):
            native_dir = (manifest_path.parent / manifest["diagnostics_dir"]).resolve()
        reporters = manifest.get("config", {}).get("reporters", [])
        cutoffs = [entry.get("params", {}).get("cutoff") for entry in reporters if entry.get("name") == reporter]
        if len(cutoffs) == 1 and cutoffs[0] is not None:
            configured = cutoffs[0]
            if configured != 10:
                raise ValueError(f"Report cutoff is {configured}: {report_dir}. {guidance}")

    observed = {}
    pattern = re.compile(r"\bGF-(?:RNOD|JSD)@(\d+)\s*=")
    for path in native_dir.glob("*.GFRnev"):
        cutoffs = {int(value) for value in pattern.findall(path.read_text(encoding="utf-8"))}
        observed[path.name] = cutoffs
        if cutoffs and cutoffs != {10}:
            raise ValueError(f"Evaluator output records cutoff(s) {sorted(cutoffs)}: {path}. {guidance}")
    if configured == 10:
        return
    required = [f"{stage}.{axis}.GFRnev" for stage in ("retrieval", *generation_stages) for axis in axes]
    missing = [name for name in required if observed.get(name) != {10}]
    if missing:
        raise ValueError(
            f"No unambiguous cutoff=10 evidence for {report_dir}: missing {missing}. "
            f"Keep the evaluation manifest or the native evaluator outputs. {guidance}"
        )


def load_report_native(
    record: Mapping[str, Any], *, manifest_base: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read per-topic metric scores, retaining zero-score rows."""
    meta = _metadata(record)
    report_dir = Path(str(record["report_dir"])).expanduser()
    if not report_dir.is_absolute():
        report_dir = manifest_base / report_dir
    report_dir = report_dir.resolve()
    comparison_path = report_dir / "comparison.csv"
    report_bytes = comparison_path.read_bytes()
    raw = pd.read_csv(io.BytesIO(report_bytes), dtype={"qid": str}, keep_default_na=False)
    required = {"stage", "qid", "citation_policy"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Incomplete comparison schema: {comparison_path}")
    if raw["qid"].eq("").any():
        raise ValueError(f"Empty topic key: {comparison_path}")
    policies = [policy for policy in CITATION_POLICIES if raw["citation_policy"].eq(policy).any()]
    if not policies:
        raise ValueError(f"No supported generation citation policy: {comparison_path}")
    _require_metric10(
        report_dir, meta["topic_type"],
        generation_stages=tuple(GENERATION_STAGES[policy] for policy in policies),
    )
    if meta["topic_type"] == "TREC":
        required = {"attribute", "GF-JSD@0010"}
        if not required.issubset(raw.columns):
            raise ValueError(f"Missing TREC Metric@10 columns: {comparison_path}")
        selected = raw.loc[raw["attribute"].isin(TREC_AXES)].copy()
        selected["attribute"] = selected["attribute"].map(TREC_AXES)
        selected["metric"] = "GF-JSD@10"
        selected["value"] = pd.to_numeric(selected["GF-JSD@0010"], errors="raise")
    else:
        metrics = FAIRWEB_METRICS.get(meta["topic_type"])
        if metrics is None or not set(metrics).issubset(raw.columns):
            raise ValueError(f"Missing FairWeb native metrics: {comparison_path}")
        selected = raw.melt(
            id_vars=["stage", "qid", "citation_policy"],
            value_vars=list(metrics), var_name="report_metric", value_name="value",
        )
        selected["attribute"] = selected["report_metric"].map({key: value[0] for key, value in metrics.items()})
        selected["metric"] = selected["report_metric"].map({key: value[1] for key, value in metrics.items()})
        selected["value"] = pd.to_numeric(selected["value"], errors="raise")
    retrieval = selected.loc[
        (selected["stage"] == "retrieval") & (selected["citation_policy"] == "retrieval_qrels"),
        ["qid", "attribute", "metric", "value"],
    ].rename(columns={"value": "retrieval"})
    keys = ["qid", "attribute", "metric"]
    if retrieval.empty or retrieval.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate topic/stage rows: {comparison_path}")
    frames = []
    for policy in policies:
        generation = selected.loc[
            (selected["stage"] == GENERATION_STAGES[policy])
            & (selected["citation_policy"] == policy),
            ["qid", "attribute", "metric", "value"],
        ].rename(columns={"value": "generation"})
        if generation.empty or generation.duplicated(keys).any():
            raise ValueError(f"Missing or duplicate {policy} topic/stage rows: {comparison_path}")
        paired = retrieval.merge(generation, on=keys, how="outer", validate="one_to_one", indicator=True)
        if not paired["_merge"].eq("both").all():
            raise ValueError(f"Unpaired retrieval/generation topics for {policy}: {comparison_path}")
        if not paired.groupby("qid").size().eq(2).all():
            raise ValueError(f"Each topic must have both native attributes: {comparison_path}")
        values = paired[["retrieval", "generation"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"Invalid native scores: {comparison_path}")
        frames.append(paired.drop(columns="_merge").assign(
            **meta, source_id=_source_id(meta), citation_policy=policy
        )[list(NATIVE_COLUMNS)])
    native = pd.concat(frames, ignore_index=True)
    return native, {
        "role": "domain reporter comparison",
        "path": str(comparison_path),
        "metadata": meta,
        "topics": int(native["qid"].nunique()),
        "native_rows": len(native),
    }


def _validate_utility_observations(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate one ERR and one iRBU score per topic, run and citation policy."""
    if tuple(frame.columns) != UTILITY_COLUMNS:
        raise ValueError(f"Unexpected utility schema: {tuple(frame.columns)}")
    if frame.empty or frame.isna().any().any():
        raise ValueError("Utility observations must be nonempty and complete")
    identifiers = [column for column in UTILITY_COLUMNS if column not in {"construction", "retrieval", "generation"}]
    if frame[identifiers].eq("").any().any():
        raise ValueError("Utility observation identifiers cannot be empty")
    if not set(frame["topic_type"]).issubset({"Movie", "Researcher", "TREC"}):
        raise ValueError("Utility topic_type must be Movie, Researcher, or TREC")
    if not set(frame["cohort"]).issubset({"participant", "oracle", "worst"}):
        raise ValueError("Utility cohort must be participant, oracle, or worst")
    if not set(frame["citation_policy"]).issubset(CITATION_POLICIES):
        raise ValueError("Utility observations contain an unsupported citation policy")
    if set(frame["metric"]) != set(UTILITY_METRICS):
        raise ValueError("Utility observations require ERR@10 and iRBU@10")
    keys = [column for column in UTILITY_COLUMNS if column not in {"source_id", "retrieval", "generation"}]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate utility observation key")
    topic_keys = [column for column in keys if column != "metric"]
    if not frame.groupby(topic_keys, dropna=False)["metric"].nunique().eq(2).all():
        raise ValueError("Each utility topic must have both ERR@10 and iRBU@10")
    values = frame[["retrieval", "generation"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Utility scores must be finite and within [0, 1]")
    return {
        "rows": len(frame), "topic_run_policy_rows": int(frame.groupby(topic_keys, dropna=False).ngroups),
        "metric_rows": {metric: int(frame["metric"].eq(metric).sum()) for metric in UTILITY_METRICS},
        "citation_policy_rows": {policy: int(frame["citation_policy"].eq(policy).sum())
                                 for policy in CITATION_POLICIES if frame["citation_policy"].eq(policy).any()},
    }


def load_utility_bundle(path: Path) -> pd.DataFrame:
    """Read the attribute-independent ERR@10 and iRBU@10 score bundle."""
    frame = pd.read_csv(
        Path(path).expanduser().resolve(),
        dtype={column: str for column in UTILITY_COLUMNS if column not in {"retrieval", "generation"}},
        keep_default_na=False, float_precision="round_trip",
    )
    _validate_utility_observations(frame)
    return frame


def _load_report_utility(comparison_path: Path, meta: Mapping[str, str], policies: list[str]) -> pd.DataFrame:
    """Extract utility after the native loader has verified the report's cutoff."""
    raw = pd.read_csv(comparison_path, dtype={"qid": str}, keep_default_na=False)
    selected = raw.loc[
        ((raw["stage"] == "retrieval") & (raw["citation_policy"] == "retrieval_qrels"))
        | (raw["citation_policy"].isin(policies)
           & raw["stage"].eq(raw["citation_policy"].map(GENERATION_STAGES)))
    ].copy()
    stage_keys = ["stage", "qid", "citation_policy"]
    metrics = []
    for metric in UTILITY_METRICS:
        if meta["topic_type"] == "TREC":
            column = metric.replace("@10", "@0010")
            if column not in selected:
                raise ValueError(f"Missing utility column {column}: {comparison_path}")
            left = selected.loc[selected["attribute"].eq("TREC-PAGE-GEO"), stage_keys + [column]]
            right = selected.loc[selected["attribute"].eq("TREC-GENDER"), stage_keys + [column]]
            paired = left.merge(right, on=stage_keys, how="outer", validate="one_to_one", indicator=True)
            if paired.empty or not paired["_merge"].eq("both").all():
                raise ValueError(f"Unpaired utility attribute rows for {metric}: {comparison_path}")
            left_values = pd.to_numeric(paired[f"{column}_x"], errors="raise")
            right_values = pd.to_numeric(paired[f"{column}_y"], errors="raise")
            values = paired[stage_keys].copy()
        else:
            prefixes = {"Movie": ("ratings", "origin"), "Researcher": ("hindex", "gender")}[meta["topic_type"]]
            columns = [f"{prefix}_{metric.split('@')[0]}" for prefix in prefixes]
            if not set(columns).issubset(selected.columns):
                raise ValueError(f"Missing utility columns {columns}: {comparison_path}")
            left_values, right_values = (pd.to_numeric(selected[column], errors="raise") for column in columns)
            values = selected[stage_keys].copy()
        if not np.array_equal(left_values.to_numpy(), right_values.to_numpy()):
            raise ValueError(f"Utility differs between fairness attributes for {metric}: {comparison_path}")
        values["metric"] = metric
        values["value"] = left_values.to_numpy()
        metrics.append(values)
    scores = pd.concat(metrics, ignore_index=True)
    keys = ["qid", "metric"]
    retrieval = scores.loc[scores["stage"].eq("retrieval") & scores["citation_policy"].eq("retrieval_qrels"),
                           keys + ["value"]].rename(columns={"value": "retrieval"})
    frames = []
    for policy in policies:
        generation = scores.loc[scores["stage"].eq(GENERATION_STAGES[policy]) & scores["citation_policy"].eq(policy),
                                keys + ["value"]].rename(columns={"value": "generation"})
        paired = retrieval.merge(generation, on=keys, how="outer", validate="one_to_one", indicator=True)
        if paired.empty or not paired["_merge"].eq("both").all():
            raise ValueError(f"Unpaired retrieval/generation utility topics for {policy}: {comparison_path}")
        frames.append(paired.drop(columns="_merge").assign(
            **meta, source_id=_source_id(meta), citation_policy=policy,
        )[list(UTILITY_COLUMNS)])
    utility = pd.concat(frames, ignore_index=True)
    _validate_utility_observations(utility)
    return utility


def scores_from_reports(*, reports_manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    """Build portable native scores from any nonempty set of evaluation reports."""
    from .results import ordered_models

    reports_manifest_path = Path(reports_manifest_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite score output: {output_dir}")
    registry_bytes = reports_manifest_path.read_bytes()
    registry = json.loads(registry_bytes)
    if registry.get("schema_version") != 1 or not isinstance(registry.get("runs"), list) or not registry["runs"]:
        raise ValueError("Reports manifest requires schema_version=1 and a nonempty runs[]")
    records = registry["runs"]
    identities = [tuple(_metadata(record)[key] for key in _IDENTITY_COLUMNS) for record in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Reports manifest repeats a dataset/domain/model/run identity")
    frames, utility_frames, sources = [], [], []
    for record in records:
        frame, source = load_report_native(record, manifest_base=reports_manifest_path.parent)
        frames.append(frame)
        utility_frames.append(_load_report_utility(
            Path(source["path"]), source["metadata"],
            [policy for policy in CITATION_POLICIES if frame["citation_policy"].eq(policy).any()],
        ))
        source["path"] = os.path.relpath(source["path"], output_dir)
        sources.append(source)
    native = pd.concat(frames, ignore_index=True)
    native = native.assign(
        _policy_order=native["citation_policy"].map({policy: index for index, policy in enumerate(CITATION_POLICIES)}),
        _cohort_order=native["cohort"].map({"participant": 0, "oracle": 1, "worst": 2}),
        _model_order=native["model"].map({model: index for index, model in enumerate(ordered_models(native["model"]))}),
    ).sort_values([
        "_policy_order", "_cohort_order", "dataset", "topic_type", "attribute", "construction",
        "_model_order", "run", "qid", "source_id",
    ]).drop(columns=["_policy_order", "_cohort_order", "_model_order"]).reset_index(drop=True)
    checks = validate_native_observations(native)
    utility = pd.concat(utility_frames, ignore_index=True)
    utility = utility.assign(
        _policy_order=utility["citation_policy"].map({policy: index for index, policy in enumerate(CITATION_POLICIES)}),
        _cohort_order=utility["cohort"].map({"participant": 0, "oracle": 1, "worst": 2}),
        _model_order=utility["model"].map({model: index for index, model in enumerate(ordered_models(utility["model"]))}),
    ).sort_values([
        "_policy_order", "_cohort_order", "dataset", "topic_type", "metric", "construction",
        "_model_order", "run", "qid", "source_id",
    ]).drop(columns=["_policy_order", "_cohort_order", "_model_order"]).reset_index(drop=True)
    utility_checks = _validate_utility_observations(utility)
    output_dir.mkdir(parents=True)
    bundle_path = output_dir / "fairness_scores.csv.gz"
    _write_native_bundle(native, bundle_path)
    utility_path = output_dir / "utility_scores.csv.gz"
    _write_native_bundle(utility, utility_path)
    manifest_path = output_dir / "source_manifest.json"
    manifest = {
        "schema_version": 3,
        "bundle": {"path": bundle_path.name, "compression": "gzip", "columns": list(NATIVE_COLUMNS)},
        "utility_bundle": {"path": utility_path.name, "compression": "gzip", "columns": list(UTILITY_COLUMNS), "checks": utility_checks},
        "parameters": {"cutoff": 10, "citation_policies": [policy for policy in CITATION_POLICIES if native["citation_policy"].eq(policy).any()], "output_population": "all generated outputs", "difference_direction": "retrieval_minus_generation", "composites_stored": False},
        "checks": checks,
        "reports": len(records),
        "sources": sources,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "status": "PASS", "reports": len(records), "native_rows": len(native),
        "bundle": str(bundle_path),
        "utility_bundle": str(utility_path), "utility_rows": len(utility),
        "manifest": str(manifest_path),
    }


__all__ = ["scores_from_reports", "load_report_native", "load_utility_bundle"]
