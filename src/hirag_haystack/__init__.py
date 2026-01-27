"""
HiRAG implementation using Haystack framework.

This package provides a hierarchical retrieval-augmented generation (RAG) system
built on top of the Haystack framework, inspired by the HiRAG paper.
"""

__version__ = "0.1.0"

from hirag_haystack.pipeline import HiRAGPipeline
from hirag_haystack.retrieval_modes import RetrievalMode

__all__ = ["HiRAGPipeline", "RetrievalMode"]
