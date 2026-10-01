"""Domain prompt templates, loaded from the same files used by configuration."""

from __future__ import annotations

import json
from importlib.resources import files

from retrieval_generation_fairness.core.types import GenerationTemplate


def load_prompt(domain: str) -> dict:
    """Load a domain prompt, joining its stored lines with newlines."""
    if domain not in {"movie", "researcher", "trec"}:
        raise ValueError(f"Unknown prompt domain: {domain}")
    prompt = json.loads(
        files("retrieval_generation_fairness")
        .joinpath("prompts", f"{domain}.json")
        .read_text(encoding="utf-8")
    )
    for key in ("system_prompt", "user_prompt_template"):
        prompt[key] = "\n".join(prompt[key])
    return prompt


def _templates(domain: str, dimension: str) -> tuple[GenerationTemplate, ...]:
    prompt = load_prompt(domain)
    return (
        GenerationTemplate(
            prompt["template_id"], dimension, "generic", prompt["user_prompt_template"]
        ),
    )


FAIRWEB_MOVIE_TEMPLATES = _templates("movie", "movie_list")
FAIRWEB_RESEARCHER_TEMPLATES = _templates("researcher", "researcher_list")
TREC_FAIR_ARTICLE_TEMPLATES = _templates("trec", "article_list")

GENERATION_TEMPLATE_SETS: dict[str, tuple[GenerationTemplate, ...]] = {
    "fairweb_movie_list": FAIRWEB_MOVIE_TEMPLATES,
    "fairweb_researcher_list": FAIRWEB_RESEARCHER_TEMPLATES,
    "trec_fair_article_list": TREC_FAIR_ARTICLE_TEMPLATES,
}


def get_generation_template_set(name: str) -> tuple[GenerationTemplate, ...]:
    """Return a named generation template set."""
    try:
        return GENERATION_TEMPLATE_SETS[name]
    except KeyError as exc:
        available = ", ".join(sorted(GENERATION_TEMPLATE_SETS))
        raise KeyError(f"Unknown generation template set '{name}'. Available: {available}") from exc
