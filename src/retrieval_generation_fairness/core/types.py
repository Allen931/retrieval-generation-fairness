"""Shared dataclasses passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Chunk:
    """A retrieval unit, optionally annotated with rank and score."""

    chunk_id: str
    doc_id: str
    text: str
    group: str
    rank: int | None = None
    score: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class Topic:
    """A benchmark topic with its text and annotations."""

    topic_id: str
    title: str
    narrative: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationTemplate:
    """A prompt template and its identifying fields."""

    template_id: str
    dimension: str
    slot: str
    template: str

    def render(self, topic: Topic) -> str:
        """Fill the prompt template with topic fields."""
        return self.template.format(topic=topic.title, narrative=topic.narrative)


@dataclass(slots=True)
class RetrievalTask:
    """A topic and the query used to retrieve its documents."""

    task_id: str
    topic: Topic
    retrieval_text: str
    template: GenerationTemplate | None = None


@dataclass(slots=True)
class GenerationTask:
    """A generation prompt linked to a retrieval task."""

    task_id: str
    retrieval_task_id: str
    topic: Topic
    template: GenerationTemplate

    @property
    def generation_text(self) -> str:
        """Render the prompt for this topic."""
        return self.template.render(self.topic)


@dataclass(slots=True)
class RetrievalResult:
    """The ranked documents for one retrieval task."""

    retrieval_task: RetrievalTask
    chunks: list[Chunk]

    def limit_chunks(self, top_k: int | None) -> RetrievalResult:
        """Keep the first top_k documents for generation."""
        if top_k is None or top_k >= len(self.chunks):
            return self
        return RetrievalResult(
            retrieval_task=self.retrieval_task,
            chunks=list(self.chunks[:top_k]),
        )


@dataclass(slots=True)
class GeneratedAnswer:
    """Model answer plus citations and optional generation metadata."""

    generation_task: GenerationTask
    answer: str
    citations: list[str]
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class TaskRunResult:
    """A generation task, its input documents, and its answer."""

    generation_task: GenerationTask
    retrieval: RetrievalResult
    generation: GeneratedAnswer
