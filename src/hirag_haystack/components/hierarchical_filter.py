"""
Improved HierarchicalRetriever following Haystack best practices.

This version acts as a filter/re-ranker that works with standard Haystack retrievers,
following the composition pattern recommended by Haystack.
"""

from typing import List, Dict, Any, Optional
from haystack import component, Document, default_from_dict, default_to_dict
import logging

logger = logging.getLogger(__name__)


@component
class HierarchicalDocumentFilter:
    """
    Filters and organizes retrieved documents into hierarchical levels.
    
    This component works as a post-retrieval filter that:
    - Separates documents by chunk_type (local, global)
    - Identifies bridge documents (connections between levels)
    - Maintains configurable top_k for each level
    
    This follows Haystack's composition pattern where components are stateless
    and work with documents passed through the pipeline.
    """
    
    def __init__(
        self,
        top_k_local: int = 5,
        top_k_global: int = 3,
        top_k_bridge: int = 2,
    ):
        """
        Initialize the hierarchical document filter.
        
        Args:
            top_k_local: Number of local chunks to keep
            top_k_global: Number of global chunks to keep
            top_k_bridge: Number of bridge chunks to keep
        """
        self.top_k_local = top_k_local
        self.top_k_global = top_k_global
        self.top_k_bridge = top_k_bridge
        
        logger.info(
            f"Initialized HierarchicalDocumentFilter with "
            f"top_k_local={top_k_local}, top_k_global={top_k_global}, "
            f"top_k_bridge={top_k_bridge}"
        )
    
    @component.output_types(
        local_documents=List[Document],
        global_documents=List[Document],
        bridge_documents=List[Document],
        all_documents=List[Document]
    )
    def run(
        self,
        documents: List[Document],
        retrieve_local: bool = True,
        retrieve_global: bool = True,
        retrieve_bridge: bool = True,
    ) -> Dict[str, List[Document]]:
        """
        Filter and organize documents into hierarchical levels.
        
        Args:
            documents: Retrieved documents from upstream retriever
            retrieve_local: Whether to include local knowledge
            retrieve_global: Whether to include global knowledge
            retrieve_bridge: Whether to include bridge knowledge
            
        Returns:
            Dictionary with filtered documents at each level and all combined
        """
        if not documents:
            logger.warning("Received empty document list")
            return {
                "local_documents": [],
                "global_documents": [],
                "bridge_documents": [],
                "all_documents": []
            }
        
        logger.debug(f"Filtering {len(documents)} documents hierarchically")
        
        # Separate documents by chunk type
        local_docs = []
        global_docs = []
        other_docs = []
        
        for doc in documents:
            chunk_type = doc.meta.get("chunk_type", "")
            if chunk_type == "local":
                local_docs.append(doc)
            elif chunk_type == "global":
                global_docs.append(doc)
            else:
                other_docs.append(doc)
        
        # Apply top_k limits
        if retrieve_local:
            local_docs = local_docs[:self.top_k_local]
        else:
            local_docs = []
        
        if retrieve_global:
            global_docs = global_docs[:self.top_k_global]
        else:
            global_docs = []
        
        # Bridge documents are those not in local or global
        bridge_docs = []
        if retrieve_bridge:
            local_ids = {doc.id for doc in local_docs}
            global_ids = {doc.id for doc in global_docs}
            
            bridge_candidates = [
                doc for doc in other_docs
                if doc.id not in local_ids and doc.id not in global_ids
            ]
            bridge_docs = bridge_candidates[:self.top_k_bridge]
        
        # Combine all retrieved documents
        all_docs = local_docs + global_docs + bridge_docs
        
        logger.info(
            f"Filtered documents: {len(local_docs)} local, "
            f"{len(global_docs)} global, {len(bridge_docs)} bridge"
        )
        
        return {
            "local_documents": local_docs,
            "global_documents": global_docs,
            "bridge_documents": bridge_docs,
            "all_documents": all_docs
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize component to dictionary."""
        return default_to_dict(
            self,
            top_k_local=self.top_k_local,
            top_k_global=self.top_k_global,
            top_k_bridge=self.top_k_bridge,
        )
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HierarchicalDocumentFilter":
        """Deserialize component from dictionary."""
        return default_from_dict(cls, data)
