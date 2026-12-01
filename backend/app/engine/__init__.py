"""Keyword engine: normalize, tokenize, stop words, lemmas, n-grams, density, field limits and warnings.

Pure functions only (no I/O), so the API, the worker and later tools can all call analyze() (store listings
and pasted text) and analyze_texts() (any named texts, such as screenshot captions).
"""

from app.engine.density import analyze, analyze_texts
from app.engine.results import AnalysisResult, TextsAnalysisResult

__all__ = ["AnalysisResult", "TextsAnalysisResult", "analyze", "analyze_texts"]
