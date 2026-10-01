"""Analyze evaluated scores and render figures."""

from .from_reports import scores_from_reports
from .results import analyze_results

__all__ = ["analyze_results", "scores_from_reports"]
