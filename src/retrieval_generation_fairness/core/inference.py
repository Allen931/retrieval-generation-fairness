"""Build ranked inputs from a runfile and generate answers with vLLM."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ExperimentConfig
from .fairweb.researcher_workflow import (
    FairWebResearcherContextProcessor,
    FairWebResearcherRunfileArtifactBuilder,
)
from .fairweb.workflow import FairWebMovieContextProcessor, FairWebRunfileArtifactBuilder
from .generation.implementations import VLLMGenerator
from .runner.retrieval_artifact import load_retrieval_artifact, validate_retrieval_artifact
from .tasks.builder import build_generation_tasks
from .trec_fair_ranking import TrecFairArticleContextProcessor, TrecFairRunfileArtifactBuilder
from .types import RetrievalResult, TaskRunResult
from .utils.progress import make_progress_bar


def prepare_retrieval(config: ExperimentConfig, output_path: str | Path) -> list[RetrievalResult]:
    """Read the domain's runfile and documents, then save their ranked inputs."""
    output_path = Path(output_path)
    config.dataset.output_dir = str(output_path.parent)
    settings = config.retrieval_artifact_builder
    if settings is None:
        raise ValueError("Configure the domain runfile and dataset paths")
    builders = {
        "fairweb_runfile": FairWebRunfileArtifactBuilder,
        "fairweb_researcher_runfile": FairWebResearcherRunfileArtifactBuilder,
        "trec_fair_runfile": TrecFairRunfileArtifactBuilder,
    }
    if settings.name not in builders:
        raise ValueError(f"Unknown runfile format: {settings.name}")
    builders[settings.name](**settings.params).build(output_path, config)
    artifact = load_retrieval_artifact(output_path)
    validate_retrieval_artifact(output_path, config, artifact)
    return artifact.retrievals


def generate_answers(
    config: ExperimentConfig,
    output_dir: str | Path,
    artifact_path: str | Path | None = None,
) -> list[TaskRunResult]:
    """Prepare or load ranked inputs, build contexts, and save generated answers."""
    if config.generator.name != "vllm":
        raise ValueError("Inference requires a vLLM generator")
    output_dir = Path(output_dir)
    config.dataset.output_dir = str(output_dir)
    passage_top_k = config.resolved_passage_top_k()
    retrieval_depth = config.retrieval_depth()
    if (
        passage_top_k is not None
        and retrieval_depth is not None
        and passage_top_k > retrieval_depth
    ):
        raise ValueError("passage_top_k cannot exceed the retrieval-stage depth")

    if artifact_path is None:
        retrievals = prepare_retrieval(config, output_dir / "retrieval_artifact.json")
    else:
        artifact_path = Path(artifact_path)
        artifact = load_retrieval_artifact(artifact_path)
        validate_retrieval_artifact(artifact_path, config, artifact)
        retrievals = artifact.retrievals

    tasks = build_generation_tasks(
        [retrieval.retrieval_task for retrieval in retrievals],
        config.generation_template_set,
    )
    processor = None
    settings = config.context_processor
    if settings is not None:
        processors = {
            "fairweb_movie_wiki": FairWebMovieContextProcessor,
            "fairweb_researcher_profile": FairWebResearcherContextProcessor,
            "trec_fair_article": TrecFairArticleContextProcessor,
        }
        if settings.name not in processors:
            raise ValueError(f"Unknown context processor: {settings.name}")
        processor = processors[settings.name](**settings.params)

    contexts: dict[str, RetrievalResult] = {}
    # Truncate the original documents before adding Wiki or profile evidence.
    for retrieval in retrievals:
        task_id = retrieval.retrieval_task.task_id
        if task_id in contexts:
            raise ValueError(f"Duplicate retrieval result for task_id={task_id}")
        limited = retrieval.limit_chunks(passage_top_k)
        contexts[task_id] = processor.process(limited) if processor is not None else limited

    missing = [task.task_id for task in tasks if task.retrieval_task_id not in contexts]
    if missing:
        raise ValueError(
            "Generation tasks are missing retrieval rankings. "
            f"First missing task ids: {', '.join(missing[:5])}"
        )

    generator = VLLMGenerator(**config.generator.params)
    batch_size = generator.batch_size_hint(len(tasks))
    results: list[TaskRunResult] = []
    bar = make_progress_bar(total=len(tasks), desc="generation", unit="task")
    try:
        for index in range(0, len(tasks), batch_size):
            batch = tasks[index : index + batch_size]
            answers = generator.generate_batch(
                [(task, contexts[task.retrieval_task_id].chunks) for task in batch]
            )
            results.extend(
                TaskRunResult(task, contexts[task.retrieval_task_id], answer)
                for task, answer in zip(batch, answers, strict=True)
            )
            bar.update(len(batch))
            bar.set_postfix_str(batch[-1].task_id, refresh=False)
    finally:
        bar.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_jsonl_result_row(result) for result in results]
    (output_dir / "answers.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return results


def _jsonl_result_row(result: TaskRunResult) -> dict[str, object]:
    """Serialize the answer, generation input, citations, and retrieved chunk IDs."""
    return {
        "task_id": result.generation_task.task_id,
        "topic_id": result.generation_task.topic.topic_id,
        "generation_prompt": result.generation_task.generation_text,
        "generation_input": _stringify_result_value(
            result.generation.metadata.get("generation_input", "")
        ),
        "answer": result.generation.answer,
        "citations": list(result.generation.citations),
        "retrieved_chunk_ids": [chunk.chunk_id for chunk in result.retrieval.chunks],
    }


def _stringify_result_value(value: object) -> str:
    """Normalize optional generation metadata into text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)
