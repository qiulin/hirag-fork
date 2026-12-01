"""Hierarchical text splitter component for HiRAG."""

from typing import List, Dict, Any, Optional
from haystack import component, Document, default_from_dict, default_to_dict
from haystack.components.preprocessors import DocumentSplitter


@component
class HierarchicalDocumentSplitter:
    """
    Splits documents into hierarchical chunks (local and global).
    
    Local chunks are smaller, detailed pieces of text.
    Global chunks are larger, summarized pieces that provide context.
    """
    
    def __init__(
        self,
        local_split_length: int = 200,
        local_split_overlap: int = 50,
        global_split_length: int = 800,
        global_split_overlap: int = 100,
        split_by: str = "word",
    ):
        """
        Initialize the hierarchical document splitter.
        
        Args:
            local_split_length: Number of units (e.g., words) for local (detailed) chunks
            local_split_overlap: Overlap between local chunks
            global_split_length: Number of units for global (context) chunks
            global_split_overlap: Overlap between global chunks
            split_by: Split by 'word', 'sentence', or 'passage'
        """
        self.local_split_length = local_split_length
        self.local_split_overlap = local_split_overlap
        self.global_split_length = global_split_length
        self.global_split_overlap = global_split_overlap
        self.split_by = split_by
        
        # Create splitters for local and global chunks
        self.local_splitter = DocumentSplitter(
            split_by=split_by,
            split_length=local_split_length,
            split_overlap=local_split_overlap,
        )
        
        self.global_splitter = DocumentSplitter(
            split_by=split_by,
            split_length=global_split_length,
            split_overlap=global_split_overlap,
        )
    
    @component.output_types(local_documents=List[Document], global_documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Split documents into local and global hierarchical chunks.
        
        Args:
            documents: List of documents to split
            
        Returns:
            Dictionary with 'local_documents' and 'global_documents' keys
        """
        # Split into local chunks
        local_result = self.local_splitter.run(documents=documents)
        local_docs = local_result["documents"]
        
        # Split into global chunks
        global_result = self.global_splitter.run(documents=documents)
        global_docs = global_result["documents"]
        
        # Add metadata to distinguish chunk types
        for doc in local_docs:
            doc.meta["chunk_type"] = "local"
            
        for doc in global_docs:
            doc.meta["chunk_type"] = "global"
        
        return {
            "local_documents": local_docs,
            "global_documents": global_docs,
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize component to dictionary."""
        return default_to_dict(
            self,
            local_split_length=self.local_split_length,
            local_split_overlap=self.local_split_overlap,
            global_split_length=self.global_split_length,
            global_split_overlap=self.global_split_overlap,
            split_by=self.split_by,
        )
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HierarchicalDocumentSplitter":
        """Deserialize component from dictionary."""
        return default_from_dict(cls, data)
