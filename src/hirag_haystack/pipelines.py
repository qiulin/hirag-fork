"""
Factory functions for creating HiRAG pipelines following Haystack best practices.

This module provides factory functions that create standard Haystack Pipeline objects
instead of wrapping them in a custom class. This allows users to:
- Use all Haystack Pipeline features (visualization, debugging, serialization)
- Integrate with other Haystack tools
- Customize pipelines more easily
"""

from typing import Optional
from pathlib import Path

from haystack import Pipeline, Document
from haystack.components.embedders import (
    SentenceTransformersTextEmbedder,
    SentenceTransformersDocumentEmbedder,
)
from haystack.components.writers import DocumentWriter
from haystack.components.retrievers import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DocumentStore

from hirag_haystack.components.hierarchical_splitter import HierarchicalDocumentSplitter
from hirag_haystack.components.hierarchical_filter import HierarchicalDocumentFilter
from hirag_haystack.config import HiRAGConfig


def create_hirag_indexing_pipeline(
    document_store: DocumentStore,
    config: Optional[HiRAGConfig] = None,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Pipeline:
    """
    Create a HiRAG indexing pipeline following Haystack best practices.
    
    This function returns a standard Haystack Pipeline that can be used directly
    with all Haystack features.
    
    Args:
        document_store: Any Haystack DocumentStore (InMemory, Elasticsearch, etc.)
        config: Optional HiRAGConfig for customization
        embedding_model: Model name for embeddings
        
    Returns:
        Configured Haystack Pipeline for indexing
        
    Example:
        >>> from haystack.document_stores.in_memory import InMemoryDocumentStore
        >>> from haystack import Document
        >>> 
        >>> document_store = InMemoryDocumentStore()
        >>> pipeline = create_hirag_indexing_pipeline(document_store)
        >>> 
        >>> # Use standard Haystack Pipeline methods
        >>> result = pipeline.run({"documents": [Document(content="...")]})
        >>> 
        >>> # Visualize the pipeline
        >>> pipeline.draw("indexing_pipeline.png")
    """
    if config is None:
        config = HiRAGConfig()
    
    pipeline = Pipeline()
    
    # Add hierarchical splitter
    splitter = HierarchicalDocumentSplitter(
        local_split_length=config.local_split_length,
        local_split_overlap=config.local_split_overlap,
        global_split_length=config.global_split_length,
        global_split_overlap=config.global_split_overlap,
        split_by=config.split_by,
    )
    pipeline.add_component("splitter", splitter)
    
    # Add embedders for local and global documents
    local_embedder = SentenceTransformersDocumentEmbedder(
        model=embedding_model
    )
    global_embedder = SentenceTransformersDocumentEmbedder(
        model=embedding_model
    )
    
    pipeline.add_component("local_embedder", local_embedder)
    pipeline.add_component("global_embedder", global_embedder)
    
    # Add writers
    local_writer = DocumentWriter(document_store=document_store)
    global_writer = DocumentWriter(document_store=document_store)
    
    pipeline.add_component("local_writer", local_writer)
    pipeline.add_component("global_writer", global_writer)
    
    # Connect components
    pipeline.connect("splitter.local_documents", "local_embedder.documents")
    pipeline.connect("splitter.global_documents", "global_embedder.documents")
    pipeline.connect("local_embedder.documents", "local_writer.documents")
    pipeline.connect("global_embedder.documents", "global_writer.documents")
    
    return pipeline


def create_hirag_query_pipeline(
    document_store: DocumentStore,
    config: Optional[HiRAGConfig] = None,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Pipeline:
    """
    Create a HiRAG query pipeline following Haystack best practices.
    
    This function returns a standard Haystack Pipeline that uses:
    1. Standard Haystack retriever for document retrieval
    2. HierarchicalDocumentFilter for organizing results by level
    
    Args:
        document_store: Any Haystack DocumentStore
        config: Optional HiRAGConfig for customization
        embedding_model: Model name for embeddings
        
    Returns:
        Configured Haystack Pipeline for querying
        
    Example:
        >>> query_pipeline = create_hirag_query_pipeline(document_store)
        >>> 
        >>> # Query with hierarchical filtering
        >>> result = query_pipeline.run({
        ...     "query_embedder": {"text": "What is machine learning?"},
        ...     "hierarchical_filter": {
        ...         "retrieve_local": True,
        ...         "retrieve_global": True,
        ...         "retrieve_bridge": True
        ...     }
        ... })
        >>> 
        >>> # Access hierarchical results
        >>> local_docs = result["hierarchical_filter"]["local_documents"]
        >>> global_docs = result["hierarchical_filter"]["global_documents"]
    """
    if config is None:
        config = HiRAGConfig()
    
    pipeline = Pipeline()
    
    # Add query embedder
    query_embedder = SentenceTransformersTextEmbedder(model=embedding_model)
    pipeline.add_component("query_embedder", query_embedder)
    
    # Add standard Haystack retriever
    # Retrieve more documents than needed so filter can select from them
    total_k = config.top_k_local + config.top_k_global + config.top_k_bridge + 5
    retriever = InMemoryEmbeddingRetriever(
        document_store=document_store,
        top_k=total_k,
    )
    pipeline.add_component("retriever", retriever)
    
    # Add hierarchical filter
    hierarchical_filter = HierarchicalDocumentFilter(
        top_k_local=config.top_k_local,
        top_k_global=config.top_k_global,
        top_k_bridge=config.top_k_bridge,
    )
    pipeline.add_component("hierarchical_filter", hierarchical_filter)
    
    # Connect components
    pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "hierarchical_filter.documents")
    
    return pipeline


def create_naive_rag_pipeline(
    document_store: DocumentStore,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
) -> Pipeline:
    """
    Create a simple naive RAG pipeline for comparison.
    
    Args:
        document_store: Any Haystack DocumentStore
        embedding_model: Model name for embeddings
        top_k: Number of documents to retrieve
        
    Returns:
        Standard RAG pipeline without hierarchical features
    """
    from haystack.components.preprocessors import DocumentSplitter
    
    # Indexing pipeline
    indexing = Pipeline()
    splitter = DocumentSplitter(split_by="word", split_length=512)
    embedder = SentenceTransformersDocumentEmbedder(model=embedding_model)
    writer = DocumentWriter(document_store=document_store)
    
    indexing.add_component("splitter", splitter)
    indexing.add_component("embedder", embedder)
    indexing.add_component("writer", writer)
    
    indexing.connect("splitter.documents", "embedder.documents")
    indexing.connect("embedder.documents", "writer.documents")
    
    # Query pipeline
    query = Pipeline()
    query_embedder = SentenceTransformersTextEmbedder(model=embedding_model)
    retriever = InMemoryEmbeddingRetriever(document_store=document_store, top_k=top_k)
    
    query.add_component("query_embedder", query_embedder)
    query.add_component("retriever", retriever)
    
    query.connect("query_embedder.embedding", "retriever.query_embedding")
    
    return indexing, query
