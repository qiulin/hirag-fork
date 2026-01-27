"""Hierarchical retriever component for HiRAG."""

from typing import List, Dict, Any, Optional
from haystack import component, Document, default_from_dict, default_to_dict
from haystack.document_stores.types import DocumentStore
from haystack.components.retrievers import InMemoryEmbeddingRetriever


@component
class HierarchicalRetriever:
    """
    Retrieves documents at multiple hierarchical levels (local, global, bridge).
    
    This component can retrieve:
    - Local knowledge: detailed, specific chunks
    - Global knowledge: high-level, contextual chunks
    - Bridge knowledge: connections between local and global
    """
    
    def __init__(
        self,
        document_store: DocumentStore,
        top_k_local: int = 5,
        top_k_global: int = 3,
        top_k_bridge: int = 2,
    ):
        """
        Initialize the hierarchical retriever.
        
        Args:
            document_store: Document store containing indexed documents
            top_k_local: Number of local chunks to retrieve
            top_k_global: Number of global chunks to retrieve
            top_k_bridge: Number of bridge chunks to retrieve
        """
        self.document_store = document_store
        self.top_k_local = top_k_local
        self.top_k_global = top_k_global
        self.top_k_bridge = top_k_bridge
        
    @component.output_types(
        local_documents=List[Document],
        global_documents=List[Document],
        bridge_documents=List[Document]
    )
    def run(
        self,
        query_embedding: List[float],
        retrieve_local: bool = True,
        retrieve_global: bool = True,
        retrieve_bridge: bool = True,
    ) -> Dict[str, Any]:
        """
        Retrieve documents at different hierarchical levels.
        
        Args:
            query_embedding: Embedding vector of the query
            retrieve_local: Whether to retrieve local knowledge
            retrieve_global: Whether to retrieve global knowledge
            retrieve_bridge: Whether to retrieve bridge knowledge
            
        Returns:
            Dictionary with retrieved documents at each level
        """
        local_docs = []
        global_docs = []
        bridge_docs = []
        
        if retrieve_local:
            # Retrieve local (detailed) documents
            local_docs = self._retrieve_by_type(
                query_embedding, "local", self.top_k_local
            )
        
        if retrieve_global:
            # Retrieve global (contextual) documents
            global_docs = self._retrieve_by_type(
                query_embedding, "global", self.top_k_global
            )
        
        if retrieve_bridge:
            # Retrieve bridge documents (connections between local and global)
            bridge_docs = self._retrieve_bridge_knowledge(
                query_embedding, local_docs, global_docs
            )
        
        return {
            "local_documents": local_docs,
            "global_documents": global_docs,
            "bridge_documents": bridge_docs,
        }
    
    def _retrieve_by_type(
        self, query_embedding: List[float], chunk_type: str, top_k: int
    ) -> List[Document]:
        """Retrieve documents of a specific chunk type."""
        # Use document store's retrieval with filters
        filters = {"field": "chunk_type", "operator": "==", "value": chunk_type}
        
        try:
            docs = self.document_store.query_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters,
            )
            return docs
        except (AttributeError, NotImplementedError):
            # Fallback: retrieve all and filter manually
            all_docs = self.document_store.query_by_embedding(
                query_embedding=query_embedding,
                top_k=top_k * 3,  # Get more to ensure we have enough after filtering
            )
            filtered_docs = [
                doc for doc in all_docs
                if doc.meta.get("chunk_type") == chunk_type
            ]
            return filtered_docs[:top_k]
    
    def _retrieve_bridge_knowledge(
        self,
        query_embedding: List[float],
        local_docs: List[Document],
        global_docs: List[Document],
    ) -> List[Document]:
        """
        Retrieve bridge knowledge that connects local and global information.
        
        Bridge knowledge represents the connections and relationships between
        detailed local chunks and high-level global context.
        """
        # In a full implementation, this would find documents that:
        # 1. Are semantically between local and global chunks
        # 2. Connect concepts from both levels
        # 3. Provide transitional information
        
        # For now, we implement a simple heuristic:
        # Find documents that are relevant but not already in local or global sets
        local_ids = {doc.id for doc in local_docs}
        global_ids = {doc.id for doc in global_docs}
        
        # Retrieve more candidates
        all_candidates = self.document_store.query_by_embedding(
            query_embedding=query_embedding,
            top_k=self.top_k_local + self.top_k_global + self.top_k_bridge + 5,
        )
        
        # Filter out documents already in local or global
        bridge_candidates = [
            doc for doc in all_candidates
            if doc.id not in local_ids and doc.id not in global_ids
        ]
        
        return bridge_candidates[:self.top_k_bridge]
