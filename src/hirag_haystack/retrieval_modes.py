"""Retrieval modes for HiRAG."""

from enum import Enum


class RetrievalMode(str, Enum):
    """Defines the retrieval modes available in HiRAG."""
    
    NAIVE = "naive"  # Traditional RAG with simple retrieval
    HI = "hi"  # Full hierarchical retrieval (local + global + bridge)
    HI_LOCAL = "hi_local"  # Only local knowledge retrieval
    HI_GLOBAL = "hi_global"  # Only global knowledge retrieval
    HI_BRIDGE = "hi_bridge"  # Only bridge knowledge retrieval
    HI_NOBRIDGE = "hi_nobridge"  # Hierarchical without bridge knowledge
