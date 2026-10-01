from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from retrieval_generation_fairness.core.types import Chunk, GeneratedAnswer, GenerationTask


def _build_passage_block(passages: list[Chunk]) -> str:
    """Render ranked passages as the prompt's Context block."""
    return "\n\n".join(f"[{chunk.chunk_id}] {chunk.text}" for chunk in passages)


def _build_fairweb_numeric_passage_block(passages: list[Chunk]) -> tuple[str, list[str]]:
    """Render retrieved documents with numeric citations and attached evidence."""
    blocks: list[str] = []
    numbered_doc_chunk_ids: list[str] = []
    current_parent_doc_id = ""
    current_index = 0
    for chunk in passages:
        source_type = str(chunk.metadata.get("source_type", ""))
        if source_type in {"wiki", "researcher_profile"}:
            # Supplementary chunks share their parent document's citation id.
            supplementary_text = chunk.text.strip()
            if not supplementary_text:
                continue
            if not blocks:
                continue
            parent_doc_id = str(chunk.metadata.get("parent_retrieval_doc_id", ""))
            if parent_doc_id and parent_doc_id != current_parent_doc_id:
                continue
            label = "Supplementary movie wiki evidence" if source_type == "wiki" else "Supplementary researcher profile evidence"
            blocks[-1] += f"\n{label}: {supplementary_text}"
            continue

        current_index += 1
        current_parent_doc_id = chunk.doc_id
        # Map each numeric citation back to its original chunk id.
        numbered_doc_chunk_ids.append(chunk.chunk_id)
        if source_type == "trec_fair_doc":
            title = str(chunk.metadata.get("title", "")).strip()
            heading = f"[{current_index}] page_id: {chunk.doc_id}"
            if title:
                heading += f"\ntitle: {title}"
            blocks.append(f"{heading}\n{chunk.text}")
            continue
        blocks.append(f"[{current_index}] {chunk.text}")
    return "\n\n".join(blocks), numbered_doc_chunk_ids


def _build_generation_prompt(
    system_prompt: str,
    task: GenerationTask,
    passages: list[Chunk],
    *,
    citation_mode: str = "chunk_id",
) -> tuple[str, list[str]]:
    """Build the prompt and return its visible citation mapping."""
    if citation_mode == "fairweb_doc_number":
        passage_block, visible_citations = _build_fairweb_numeric_passage_block(passages)
    else:
        passage_block = _build_passage_block(passages)
        visible_citations = [chunk.chunk_id for chunk in passages]
    return (
        f"System: {system_prompt}\n\n"
        f"Context:\n{passage_block}\n\n"
        f"User: {task.generation_text}\nAssistant:"
    ), visible_citations


class VLLMGenerator:
    def __init__(
        self,
        model_name: str,
        api_base: str = "http://127.0.0.1:8000/v1",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        batch_size: int = 4,
        system_prompt: str = "Answer using only the retrieved evidence and cite supporting chunk ids.",
        citation_mode: str = "chunk_id",
        api_key: str | None = None,
        timeout_seconds: float = 600.0,
        completion_prompt_suffix: str = "",
    ) -> None:
        """Generate answers through a vLLM completion server."""
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.batch_size = batch_size
        self.system_prompt = system_prompt
        self.citation_mode = citation_mode
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout_seconds = timeout_seconds
        self.completion_prompt_suffix = completion_prompt_suffix

    def generate(self, task: GenerationTask, context: list[Chunk]) -> GeneratedAnswer:
        """Single-item generation delegates to the batch path."""
        return self.generate_batch([(task, context)])[0]

    def generate_batch(
        self,
        task_contexts: list[tuple[GenerationTask, list[Chunk]]],
    ) -> list[GeneratedAnswer]:
        """Request a batch of answers from vLLM's /completions endpoint."""
        if not task_contexts:
            return []

        prompt_payloads = [
            _build_generation_prompt(
                self.system_prompt,
                task,
                context,
                citation_mode=self.citation_mode,
            )
            for task, context in task_contexts
        ]
        prompts = [self._completion_prompt(prompt) for prompt, _ in prompt_payloads]
        outputs = self._completion_texts(prompts)
        if self.citation_mode == "fairweb_doc_number":
            # Preserve the document order used by numeric citations.
            default_citations = [visible for _, visible in prompt_payloads]
        else:
            default_citations = [[chunk.chunk_id for chunk in context] for _, context in task_contexts]
        return [
            GeneratedAnswer(
                generation_task=task,
                answer=output.strip(),
                citations=citations,
                metadata={
                    "generation_input": prompt,
                    "generator_api_base": self.api_base,
                    "generator_model_name": self.model_name,
                },
            )
            for (task, _context), output, citations, prompt in zip(
                task_contexts,
                outputs,
                default_citations,
                prompts,
                strict=True,
            )
        ]

    def batch_size_hint(self, total_items: int) -> int:
        """Return the client batch size."""
        del total_items
        return max(1, self.batch_size)

    def _completion_texts(self, prompts: list[str]) -> list[str]:
        payload: dict[str, object] = {
            "model": self.model_name,
            "prompt": prompts,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
        }
        data = self._post_json(f"{self.api_base}/completions", payload)
        choices = data.get("choices")
        if not isinstance(choices, list):
            raise RuntimeError(f"OpenAI-compatible completion response has no choices: {data!r}")
        outputs = [""] * len(prompts)
        for fallback_index, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            index = choice.get("index", fallback_index)
            try:
                output_index = int(index)
            except (TypeError, ValueError):
                output_index = fallback_index
            if 0 <= output_index < len(outputs):
                outputs[output_index] = str(choice.get("text", ""))
        return outputs

    def _completion_prompt(self, prompt: str) -> str:
        if not self.completion_prompt_suffix:
            return prompt
        return prompt + self.completion_prompt_suffix

    def _post_json(self, url: str, payload: dict[str, object]) -> dict[str, object]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible request failed: {exc.code} {detail}") from exc
