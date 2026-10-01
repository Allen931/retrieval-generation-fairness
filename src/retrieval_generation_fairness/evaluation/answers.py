"""Join saved answers by topic ID and evaluate them with their domain annotations."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

from retrieval_generation_fairness.configuration import config_for_save, experiment_path, load_config
from retrieval_generation_fairness.core.config import ExperimentConfig
from retrieval_generation_fairness.core.fairweb.workflow import _rebuild_saved_results
from retrieval_generation_fairness.core.runner.retrieval_artifact import (
    load_retrieval_artifact,
    validate_retrieval_artifact,
)
from retrieval_generation_fairness.core.tasks.builder import build_generation_tasks


_REPORTERS = {
    "fairweb_movie_list": "fairweb_movie",
    "fairweb_researcher_list": "fairweb_researcher",
    "trec_fair_article_list": "trec_fair_ranking",
}
_ACTIVE_TREC = ("TREC-PAGE-GEO", "TREC-GENDER")


class EvaluationInputError(ValueError):
    """External evaluation inputs are incomplete, inconsistent, or unsafe."""


def _path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise EvaluationInputError(f"Missing {label}: {path}")


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def validate_ntcir_inputs(ntcir_dir: str | Path, domain: str) -> list[Path]:
    """Validate the evaluator and its target distribution files.

    FairWeb reads ordered vectors from the evaluator directory. TREC reads
    named JSON distributions from its experiment config.
    """
    ntcir = Path(ntcir_dir).expanduser().resolve()
    binary = ntcir / "ntcir_eval"
    _require_file(binary, "NTCIREVAL executable")
    if not os.access(binary, os.X_OK):
        raise EvaluationInputError(f"NTCIREVAL is not executable: {binary}")
    inputs = [binary]
    if domain == "trec":
        overrides = [ntcir / f"{name}.golddistr" for name in _ACTIVE_TREC]
        if any(path.exists() for path in overrides):
            raise EvaluationInputError("TREC evaluator directory must not contain local TREC-PAGE-GEO/GENDER .golddistr overrides; use the two configured JSON targets")
        return inputs
    if domain not in {"movie", "researcher"}:
        raise EvaluationInputError(f"Unsupported evaluator domain: {domain}")
    attributes = {"movie": {"M-RATINGS": 4, "M-ORIGIN": 8},
                  "researcher": {"R-HINDEX": 4, "R-GENDER": 3}}[domain]
    for attribute, groups in attributes.items():
        path = ntcir / f"{attribute}.golddistr"
        _require_file(path, "FairWeb target distribution")
        try:
            actual = [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]
        except ValueError as error:
            raise EvaluationInputError(f"Malformed target distribution: {path}") from error
        if len(actual) != groups:
            raise EvaluationInputError(f"Expected {groups} ordered groups in {path}")
        _validate_distribution(actual, path)
        inputs.append(path)
    return inputs


def _validate_distribution(values, path: Path) -> None:
    if not values or any(isinstance(v, bool) or not isinstance(v, (int, float))
                         or not math.isfinite(v) or v < 0 for v in values):
        raise EvaluationInputError(f"Target must contain finite nonnegative weights: {path}")
    # Allow rounding error in six-decimal probability values.
    if not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-5):
        raise EvaluationInputError(f"Target weights must sum to one: {path}")


def _output_path(output_dir: str | Path, inputs: list[Path]) -> Path:
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise EvaluationInputError(f"Refusing to overwrite existing evaluation output: {output}")
    for source in inputs:
        if _inside(source, output):
            raise EvaluationInputError(f"Evaluation output must not contain an input file: {source}")
    return output


def _run_output(output_dir, config, results_path, inputs) -> Path:
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise EvaluationInputError(f"Evaluation output is not a directory: {output}")
    for name in ("comparison.csv", "evaluation_manifest.json"):
        if (output / name).exists():
            raise EvaluationInputError(f"Refusing to overwrite evaluation output: {output / name}")
    _output_path(output / "evaluation", inputs)
    source_config = Path(config).expanduser().resolve() if isinstance(config, (str, Path)) else None
    results_path = Path(results_path).expanduser().resolve()
    answers_name = "answers.jsonl.gz" if results_path.suffix == ".gz" else "answers.jsonl"
    for name, source in ((answers_name, results_path),
                         ("config.json", source_config)):
        target = output / name
        if target.exists() and target.resolve() != source:
            raise EvaluationInputError(f"Refusing to overwrite existing run file: {target}")
    return output


def validate_evaluation_config(config: ExperimentConfig | str | Path, data_root: str | Path | None = None):
    """Resolve and validate one domain evaluator, returning its effective inputs."""
    if isinstance(config, ExperimentConfig):
        parsed = deepcopy(config)
        base = Path(data_root or Path.cwd()).resolve()
        config_path = None
    else:
        config_path = Path(config).expanduser().resolve()
        _require_file(config_path, "experiment config")
        parsed = load_config(config_path, data_root=data_root)
        base = Path(data_root).expanduser().resolve() if data_root else config_path.parent
    reporter_name = _REPORTERS.get(parsed.generation_template_set)
    if reporter_name is None:
        raise EvaluationInputError(f"Unsupported saved-answer template: {parsed.generation_template_set}")
    if len(parsed.reporters) != 1 or parsed.reporters[0].name != reporter_name:
        raise EvaluationInputError(f"Saved evaluation requires exactly one {reporter_name!r} reporter")
    params = deepcopy(parsed.reporters[0].params)
    if "ntcir_dir" not in params:
        raise EvaluationInputError("Reporter must explicitly supply ntcir_dir")
    params["ntcir_dir"] = str(_path(str(params["ntcir_dir"]), base))
    domain = {"fairweb_movie": "movie", "fairweb_researcher": "researcher", "trec_fair_ranking": "trec"}[reporter_name]
    inputs = validate_ntcir_inputs(params["ntcir_dir"], domain)
    cutoff = params.get("cutoff", 10)
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 1:
        raise EvaluationInputError("Evaluation cutoff must be a positive integer")
    top_k = parsed.resolved_passage_top_k()
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise EvaluationInputError("passage_top_k must be a positive integer or null")
    if config_path is not None:
        inputs.append(config_path)
    if reporter_name == "trec_fair_ranking":
        if tuple(params.get("attributes", ())) != _ACTIVE_TREC:
            raise EvaluationInputError(f"TREC attributes must be exactly {list(_ACTIVE_TREC)}")
        distributions = params.get("world_distribution_paths")
        if not isinstance(distributions, dict) or set(distributions) != set(_ACTIVE_TREC):
            raise EvaluationInputError("TREC reporter must supply both active marginal target files")
        params["world_distribution_paths"] = {
            key: str(_path(str(value), base)) for key, value in distributions.items()
        }
        for value in params["world_distribution_paths"].values():
            target = Path(value)
            _require_file(target, "target distribution")
            inputs.append(target)
        for name, value in params["world_distribution_paths"].items():
            target = json.loads(Path(value).read_text())
            if not isinstance(target, dict) or not all(isinstance(k, str) and k for k in target):
                raise EvaluationInputError(f"Expected named target distribution: {name}: {value}")
            _validate_distribution(list(target.values()), Path(value))
        if parsed.context_processor is None or parsed.context_processor.name != "trec_fair_article":
            raise EvaluationInputError("TREC saved evaluation requires the original trec_fair_article context processor")
    allowed = {
        "fairweb_movie": {"ntcir_dir", "cutoff"},
        "fairweb_researcher": {"ntcir_dir", "cutoff"},
        "trec_fair_ranking": {"ntcir_dir", "cutoff", "attributes", "world_distribution_paths", "missing_group_policy"},
    }[reporter_name]
    if set(params) - allowed:
        raise EvaluationInputError(f"Unknown reporter parameters: {sorted(set(params) - allowed)}")
    return parsed, reporter_name, params, inputs


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvaluationInputError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise EvaluationInputError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    if not rows:
        raise EvaluationInputError(f"No saved answers: {path}")
    return rows


def _prepare(config, results_path, artifact_path, data_root=None):
    config, reporter, params, inputs = validate_evaluation_config(config, data_root)
    results_path = Path(results_path).expanduser().resolve()
    artifact_path = Path(artifact_path).expanduser().resolve()
    _require_file(results_path, "saved answers.jsonl")
    _require_file(artifact_path, "retrieval artifact")
    artifact = load_retrieval_artifact(artifact_path)
    validate_retrieval_artifact(artifact_path, config, artifact)
    retrievals = {}
    for retrieval in artifact.retrievals:
        task = retrieval.retrieval_task
        qid = task.topic.topic_id
        if not qid or qid in retrievals or task.task_id != qid:
            raise EvaluationInputError(f"Missing/duplicate/mismatched retrieval topic/task id: {qid!r}/{task.task_id!r}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", qid):
            raise EvaluationInputError(f"Unsafe topic id for evaluator filenames: {qid!r}")
        if task.template is not None:
            raise EvaluationInputError(f"Embedded retrieval-task templates are not accepted; use the configured generation template for qid={qid}")
        # Retain repeated documents in rank order, including occurrence-specific
        # ranks and scores. Content and labels must agree for a shared document ID.
        chunks_by_id = {}
        for chunk in retrieval.chunks:
            previous = chunks_by_id.get(chunk.chunk_id)
            if previous is not None and any(getattr(previous, key) != getattr(chunk, key)
                                            for key in ("doc_id", "text", "group", "metadata")):
                raise EvaluationInputError(f"Conflicting duplicate retrieval document for qid={qid}: {chunk.chunk_id}")
            chunks_by_id[chunk.chunk_id] = chunk
        retrievals[qid] = retrieval
    tasks = build_generation_tasks([r.retrieval_task for r in artifact.retrievals], config.generation_template_set)
    if len(tasks) != len(retrievals):
        raise EvaluationInputError("Saved-answer evaluation expects one generation task per topic")
    expected_tasks = {task.topic.topic_id: task for task in tasks}
    keyed_rows = {}
    for row in _rows(results_path):
        qid = row.get("topic_id")
        if not isinstance(qid, str) or not qid or qid in keyed_rows:
            raise EvaluationInputError(f"Missing or duplicate saved-answer topic_id: {qid!r}")
        if qid not in retrievals:
            raise EvaluationInputError(f"Saved-answer qid absent from artifact: {qid}")
        task = expected_tasks[qid]
        if row.get("task_id") != task.task_id:
            raise EvaluationInputError(f"Saved-answer task identity mismatch for qid={qid}: {row.get('task_id')!r} != {task.task_id!r}")
        if not isinstance(row.get("answer"), str):
            raise EvaluationInputError(f"Saved-answer answer must be a string for qid={qid}; empty string is valid")
        if not isinstance(row.get("generation_input"), str) or not row["generation_input"].strip():
            raise EvaluationInputError(f"Missing original nonempty generation_input string for qid={qid}")
        if row.get("generation_prompt") != task.generation_text:
            raise EvaluationInputError(f"Saved-answer user prompt does not match the configured topic/template for qid={qid}")
        if task.generation_text not in row["generation_input"]:
            raise EvaluationInputError(f"Original generation_input does not contain the configured topic/user prompt for qid={qid}")
        ids = row.get("retrieved_chunk_ids")
        if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            raise EvaluationInputError(f"Missing/malformed saved retrieved_chunk_ids for qid={qid}")
        selected = retrievals[qid].limit_chunks(config.resolved_passage_top_k())
        main_ids = [chunk.chunk_id for chunk in selected.chunks]
        by_id = {chunk.chunk_id: chunk for chunk in selected.chunks}
        actual = []
        parent_doc = None
        supplementary_block = set()
        supplementary_prefix = {"fairweb_movie": "wiki::", "fairweb_researcher": "researcher_profile::"}.get(reporter)
        for chunk_id in ids:
            if chunk_id in by_id:
                actual.append(chunk_id)
                parent_doc = by_id[chunk_id].doc_id
                supplementary_block = set()
            elif not (supplementary_prefix and parent_doc and chunk_id.startswith(f"{supplementary_prefix}{parent_doc}::")):
                raise EvaluationInputError(f"Unknown or incorrectly attached saved chunk {chunk_id!r} for qid={qid}")
            elif chunk_id in supplementary_block:
                raise EvaluationInputError(f"Duplicate supplementary chunk within one document occurrence for qid={qid}: {chunk_id}")
            else:
                supplementary_block.add(chunk_id)
        if actual != main_ids:
            raise EvaluationInputError(f"Saved ranking/order differs from configured artifact prefix for qid={qid}")
        keyed_rows[qid] = row
    if set(keyed_rows) != set(retrievals):
        raise EvaluationInputError(f"Artifact topics without saved answers: {sorted(set(retrievals) - set(keyed_rows))}")
    # Join answer text by topic ID and retain the artifact's topic and ranking order.
    results = _rebuild_saved_results(artifact, [keyed_rows[qid] for qid in retrievals])
    if reporter == "trec_fair_ranking":
        from retrieval_generation_fairness.core.trec_fair_ranking import TrecFairArticleContextProcessor

        processor = TrecFairArticleContextProcessor(**config.context_processor.params)
        for result in results:
            result.retrieval = processor.process(result.retrieval)
    return config, reporter, params, inputs + [results_path, artifact_path], artifact, results


def validate_run_inputs(config, results_path, artifact_path, *, data_root=None) -> dict[str, Any]:
    """Validate one run's inputs, topic IDs, rankings, and prompts."""
    _, reporter, _, inputs, _, results = _prepare(config, results_path, artifact_path, data_root)
    return {
        "reporter": reporter,
        "qids": [result.generation_task.topic.topic_id for result in results],
        "inputs": [str(path) for path in inputs],
    }


def evaluate_saved_run(config, results_path, artifact_path, output_dir, *, data_root=None) -> dict[str, Any]:
    """Evaluate one run's saved answers and write its domain reports."""
    parsed, reporter, params, inputs, artifact, results = _prepare(config, results_path, artifact_path, data_root)
    results_path = Path(results_path).expanduser().resolve()
    output = _run_output(output_dir, config, results_path, inputs)
    output.mkdir(parents=True, exist_ok=True)
    answers = output / ("answers.jsonl.gz" if results_path.suffix == ".gz" else "answers.jsonl")
    if not answers.exists():
        shutil.copyfile(results_path, answers)
    saved_config = output / "config.json"
    if not saved_config.exists():
        saved_config.write_text(json.dumps(config_for_save(parsed, output), ensure_ascii=False, indent=2) + "\n")
    diagnostics = output / "evaluation"
    if reporter == "fairweb_movie":
        from retrieval_generation_fairness.core.fairweb.workflow import evaluate_fairweb_movie_workflow

        evaluate_fairweb_movie_workflow(Path(artifact_path), results, output_dir=diagnostics, **params)
    elif reporter == "fairweb_researcher":
        from retrieval_generation_fairness.core.fairweb.researcher_workflow import evaluate_fairweb_researcher_workflow

        evaluate_fairweb_researcher_workflow(Path(artifact_path), results, output_dir=diagnostics, **params)
    else:
        from retrieval_generation_fairness.core.trec_fair_ranking import write_trec_fair_ranking_report

        write_trec_fair_ranking_report(artifact_path, diagnostics, results=results, preloaded_artifact=artifact, **params)
    report = diagnostics / reporter
    (report / "comparison.csv").rename(output / "comparison.csv")
    record = {
        "schema_version": 1,
        "report_dir": ".",
        "diagnostics_dir": report.relative_to(output).as_posix(),
        "qids": [result.generation_task.topic.topic_id for result in results],
        "inputs": [os.path.relpath(path, output) for path in inputs],
        "config": config_for_save(parsed, output),
        "inference_performed": False,
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return {"output_dir": str(output), "report_dir": str(output), "qids": record["qids"],
            "config": str(saved_config), "results": str(answers),
            "retrieval_artifact": str(Path(artifact_path).expanduser().resolve())}


def resolve_manifest_runs(manifest_path, *, data_root=None, require_saved=True) -> list[dict[str, Any]]:
    """Resolve portable run paths for both the inference and saved-answer routes."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    raw = json.loads(manifest_path.read_text())
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "runs"} or raw["schema_version"] != 1:
        raise EvaluationInputError("Expected evaluation manifest schema_version=1 with runs")
    if not isinstance(raw["runs"], list) or not raw["runs"]:
        raise EvaluationInputError("Evaluation manifest must contain at least one run")
    base = Path(data_root).expanduser().resolve() if data_root else manifest_path.parent
    resolved = []
    ids = set()
    for entry in raw["runs"]:
        required = {"id", "config", "metadata"} | ({"results", "retrieval_artifact"} if require_saved else set())
        allowed = {"id", "config", "results", "retrieval_artifact", "metadata"}
        if not isinstance(entry, dict) or not required <= set(entry) or set(entry) - allowed:
            raise EvaluationInputError(f"Every run requires {sorted(required)}; allowed fields are {sorted(allowed)}")
        run_id = entry["id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) or run_id in ids:
            raise EvaluationInputError(f"Unsafe or duplicate run id: {run_id!r}")
        if not isinstance(entry["metadata"], dict):
            raise EvaluationInputError(f"metadata must be an object for run {run_id}")
        ids.add(run_id)
        paths = {key: _path(entry[key], base) for key in ("config", "results", "retrieval_artifact") if key in entry}
        for key, path in paths.items():
            if require_saved or key != "results":
                _require_file(path, f"{run_id}/{key}")
        resolved.append({**entry, **{key: str(path) for key, path in paths.items()}})
    return resolved


def evaluate_manifest(manifest_path, output_root, *, data_root=None) -> dict[str, Any]:
    """Preflight all external runs, then write reports plus a portable manifest.

    Input: {"schema_version":1,"runs":[{"id":"run-1","config":"...",
    "results":"...","retrieval_artifact":"...","metadata":{...}}]}.
    Metadata passes unchanged to the report-source builder. All paths resolve
    relative to this manifest, or data_root when that override is supplied.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    entries = resolve_manifest_runs(manifest_path, data_root=data_root)
    output = Path(output_root).expanduser().resolve()
    target = output / "reports_manifest.json"
    runs_target = output / "runs.json"
    if target.exists() or (runs_target.exists() and runs_target != manifest_path):
        raise EvaluationInputError(f"Evaluation manifests already exist in {output}")
    prepared = []
    destinations = set()
    for entry in entries:
        run_output = output / experiment_path(entry["metadata"])
        if run_output in destinations:
            raise EvaluationInputError(f"Repeated dataset/domain/run/model output: {run_output}")
        destinations.add(run_output)
        paths = {key: Path(entry[key]) for key in ("config", "results", "retrieval_artifact")}
        validation = validate_run_inputs(paths["config"], paths["results"], paths["retrieval_artifact"], data_root=data_root)
        _run_output(run_output, paths["config"], paths["results"], [Path(path) for path in validation["inputs"]])
        prepared.append((entry, paths, run_output))
    reports, runs = [], []
    for entry, paths, run_output in prepared:
        result = evaluate_saved_run(paths["config"], paths["results"], paths["retrieval_artifact"], run_output, data_root=data_root)
        run = {"id": entry["id"], "metadata": entry["metadata"],
               **{key: os.path.relpath(result[key], output) for key in paths}}
        runs.append(run)
        reports.append({
            "id": entry["id"],
            "report_dir": Path(result["report_dir"]).relative_to(output).as_posix(),
            "metadata": entry["metadata"],
            "qids": result["qids"],
        })
    payload = {"schema_version": 1, "runs": reports}
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    runs_target.write_text(json.dumps({"schema_version": 1, "runs": runs}, ensure_ascii=False, indent=2) + "\n")
    return {"output_dir": str(output), "reports_manifest": str(target), "runs": len(reports)}
