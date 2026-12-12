"""Corrective RAG: grade search results before answering from them."""

from .claude import Claude, ModelError
from .folder import FolderSearch
from .pipeline import CorrectiveRAG, Grade, Passage, Result

__version__ = "0.1.0"
__all__ = ["Claude", "CorrectiveRAG", "FolderSearch", "Grade", "ModelError", "Passage", "Result"]
