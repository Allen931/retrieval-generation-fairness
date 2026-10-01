"""Generate answers, evaluate saved answers, and plot the resulting scores."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .configuration import config_for_save, experiment_metadata, experiment_path, load_config


def _path(value: str | Path, base: Path) -> Path:
    return (base / Path(value).expanduser()).resolve()


def _new_output(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new output path: {path}")
    return path


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare_inputs(config_path: Path, output_path: Path) -> dict[str, Any]:
    """Build the saved retrieval input from a runfile and dataset."""
    from .core.inference import prepare_retrieval

    output = _new_output(output_path)
    rows = prepare_retrieval(load_config(config_path), output)
    return {"artifact": str(output), "topics": len(rows)}


def infer_answers(config_path: Path, output_dir: Path, *, artifact_path: Path | None = None) -> dict[str, Any]:
    """Save generated answers and the exact configuration used for them."""
    from .core.inference import generate_answers

    output = _new_output(output_dir)
    config = load_config(config_path, output_dir=output)
    if config.generator.name != "vllm" or config.writer.name != "jsonl":
        raise ValueError("Inference requires a vLLM generator and JSONL answers")
    artifact = artifact_path.expanduser().resolve() if artifact_path is not None else None
    if artifact is not None and not artifact.is_file():
        raise FileNotFoundError(artifact)
    results = generate_answers(config, output, artifact_path=artifact)
    artifact = artifact or output / "retrieval_artifact.json"
    answers = output / "answers.jsonl"
    if not answers.is_file():
        raise RuntimeError(f"Inference did not save answers: {answers}")
    resolved_config = output / "config.json"
    _write_json(resolved_config, config_for_save(config, output))
    return {"config": str(resolved_config), "results": str(answers),
            "retrieval_artifact": str(artifact), "answers": len(results)}


def infer_manifest(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    """Run a list of config paths, or a manifest from an earlier experiment."""
    from .evaluation import resolve_manifest_runs

    output = _new_output(output_dir)
    manifest_path = manifest_path.expanduser().resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        if not raw or not all(isinstance(item, str) and item for item in raw):
            raise ValueError("A batch list must contain config paths")
        entries = [{"id": f"run-{index + 1}", "config": str(_path(item, manifest_path.parent)),
                    "metadata": experiment_metadata(_path(item, manifest_path.parent))}
                   for index, item in enumerate(raw)]
    else:
        entries = resolve_manifest_runs(manifest_path, require_saved=False)
    destinations = [experiment_path(entry["metadata"]) for entry in entries]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Batch contains duplicate dataset/domain/run/model combinations")
    for entry in entries:
        config = load_config(Path(entry["config"]))
        if config.generator.name != "vllm" or config.writer.name != "jsonl":
            raise ValueError(f"{entry['id']} needs a vLLM generator and JSONL answers")
        if entry.get("retrieval_artifact") and not Path(entry["retrieval_artifact"]).is_file():
            raise FileNotFoundError(entry["retrieval_artifact"])
    rows = []
    for entry, destination in zip(entries, destinations, strict=True):
        result = infer_answers(
            Path(entry["config"]), output / destination,
            artifact_path=Path(entry["retrieval_artifact"]) if entry.get("retrieval_artifact") else None,
        )
        row = {"id": entry["id"], "metadata": entry["metadata"]}
        for name in ("config", "results", "retrieval_artifact"):
            row[name] = os.path.relpath(result[name], output)
        rows.append(row)
        checkpoint = output / "completed_runs.json"
        checkpoint.write_text(json.dumps({"schema_version": 1, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    target = output / "runs.json"
    _write_json(target, {"schema_version": 1, "runs": rows})
    return {"runs": len(rows), "manifest": str(target)}


def run_pipeline(*, output_dir: Path, start: str = "inference", config_path: Path | None = None,
                 manifest_path: Path | None = None, answers_path: Path | None = None,
                 artifact_path: Path | None = None, scores_path: Path | None = None,
                 reports_manifest: Path | None = None, stop_after: str = "analysis") -> dict[str, Any]:
    """Start the same workflow at inference, saved answers, or scores."""
    if start not in {"inference", "answers", "scores"}:
        raise ValueError("start must be inference, answers, or scores")
    if stop_after not in {"prepare", "inference", "evaluation", "analysis"}:
        raise ValueError("stop_after must be prepare, inference, evaluation, or analysis")
    if start != "inference" and stop_after in {"prepare", "inference"}:
        raise ValueError("Only inference can stop after prepare or inference")
    if start == "scores":
        if stop_after != "analysis":
            raise ValueError("Scores start requires analysis")
        if (scores_path is None) == (reports_manifest is None) or any(
                item is not None for item in (config_path, manifest_path, answers_path, artifact_path)):
            raise ValueError("Scores start requires --scores or --reports")
        source = scores_path if scores_path is not None else reports_manifest
        if not source.is_file():
            raise FileNotFoundError(source)
    else:
        if (config_path is None) == (manifest_path is None) or scores_path is not None or reports_manifest is not None:
            raise ValueError("Supply one --config or --manifest for inference/answers")
        if manifest_path is not None and (answers_path is not None or artifact_path is not None):
            raise ValueError("For batches, put answer and artifact paths in the manifest")
        if start == "answers" and config_path is not None and (answers_path is None or artifact_path is None):
            raise ValueError("Starting from answers requires --answers and --artifact")
        if start == "inference" and answers_path is not None:
            raise ValueError("Use --start answers with --answers")
        if stop_after == "prepare" and (config_path is None or artifact_path is not None):
            raise ValueError("Prepare requires one --config and no existing --artifact")
    metadata = experiment_metadata(config_path) if config_path is not None else None
    output = _new_output(output_dir)
    summary: dict[str, Any] = {"start": start, "completed": []}
    if stop_after == "prepare":
        summary.update(prepare_inputs(config_path, output / "retrieval_artifact.json"))
        summary["artifact"] = os.path.relpath(summary["artifact"], output)
        summary["completed"].append("prepare")
        _write_json(output / "run.json", summary)
        return summary
    if start == "inference":
        if config_path is not None:
            inferred = infer_answers(config_path, output / experiment_path(metadata), artifact_path=artifact_path)
            manifest_path = output / "runs.json"
            _write_json(manifest_path, {"schema_version": 1, "runs": [{"id": "run", "metadata": metadata,
                        **{name: os.path.relpath(inferred[name], manifest_path.parent)
                           for name in ("config", "results", "retrieval_artifact")}}]})
        else:
            inferred = infer_manifest(manifest_path, output)
            manifest_path = Path(inferred["manifest"])
        summary["answers_manifest"] = os.path.relpath(manifest_path, output)
        summary["completed"].append("inference")
        if stop_after == "inference":
            _write_json(output / "run.json", summary)
            return summary
    elif start == "answers" and config_path is not None:
        manifest_path = output / "runs.json"
        _write_json(manifest_path, {"schema_version": 1, "runs": [{"id": "run", "metadata": metadata,
                    **{name: os.path.relpath(path.expanduser().resolve(), output)
                       for name, path in (("config", config_path), ("results", answers_path),
                                          ("retrieval_artifact", artifact_path))}}]})
    if start != "scores":
        from .evaluation import evaluate_manifest

        evaluated = evaluate_manifest(manifest_path, output)
        summary["reports_manifest"] = os.path.relpath(evaluated["reports_manifest"], output)
        summary["completed"].append("evaluation")
        if stop_after == "evaluation":
            _write_json(output / "run.json", summary)
            return summary
        reports_manifest = Path(evaluated["reports_manifest"])
    from .analysis import analyze_results, scores_from_reports

    if reports_manifest is not None:
        scores_from_reports(reports_manifest_path=reports_manifest, output_dir=output / "scores")
        scores_path = output / "scores/fairness_scores.csv.gz"
    analyze_results(source_bundle=scores_path, output_dir=output / "analysis")
    summary["analysis"] = "analysis/render_manifest.json"
    summary["completed"].append("analysis")
    _write_json(output / "run.json", summary)
    return summary
