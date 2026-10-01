"""Benchmark-task construction helpers."""

from __future__ import annotations

from retrieval_generation_fairness.core.prompts import get_generation_template_set
from retrieval_generation_fairness.core.types import GenerationTask, RetrievalTask


def build_generation_tasks(
    retrieval_tasks: list[RetrievalTask],
    generation_template_set_name: str,
) -> list[GenerationTask]:
    """Expand retrieval tasks into generation tasks, reusing template-aware retrieval tasks directly."""
    tasks: list[GenerationTask] = []
    for retrieval_task in retrieval_tasks:
        if retrieval_task.template is not None:
            tasks.append(
                GenerationTask(
                    task_id=retrieval_task.task_id,
                    retrieval_task_id=retrieval_task.task_id,
                    topic=retrieval_task.topic,
                    template=retrieval_task.template,
                )
            )
            continue
        for template in get_generation_template_set(generation_template_set_name):
            tasks.append(
                GenerationTask(
                    task_id=f"{retrieval_task.task_id}:{template.template_id}",
                    retrieval_task_id=retrieval_task.task_id,
                    topic=retrieval_task.topic,
                    template=template,
                )
            )
    return tasks
