"""Text normalization for lexical comparisons."""

from __future__ import annotations


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase text before lexical comparisons."""
    return " ".join(text.split()).strip().lower()
