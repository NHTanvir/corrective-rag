"""Corrective RAG: grade search results before answering from them."""

from .claude import Claude, ModelError
from .pipeline import CorrectiveRAG, Grade, Passage, Result

__version__ = "0.1.0"
__all__ = ["Claude", "CorrectiveRAG", "Grade", "ModelError", "Passage", "Result"]
