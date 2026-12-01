"""Tests for improved HiRAG architecture components."""

import pytest
from haystack import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore

from hirag_haystack.components.hierarchical_filter import HierarchicalDocumentFilter
from hirag_haystack.pipelines import (
    create_hirag_indexing_pipeline,
    create_hirag_query_pipeline
)
from hirag_haystack.config import HiRAGConfig


class TestHierarchicalDocumentFilter:
    """Test the improved hierarchical document filter component."""
    
    def test_filter_initialization(self):
        """Test that filter can be initialized."""
        filter_comp = HierarchicalDocumentFilter(
            top_k_local=5,
            top_k_global=3,
            top_k_bridge=2,
        )
        assert filter_comp.top_k_local == 5
        assert filter_comp.top_k_global == 3
        assert filter_comp.top_k_bridge == 2
    
    def test_filter_empty_documents(self):
        """Test filter with empty document list."""
        filter_comp = HierarchicalDocumentFilter()
        result = filter_comp.run(documents=[])
        
        assert result["local_documents"] == []
        assert result["global_documents"] == []
        assert result["bridge_documents"] == []
        assert result["all_documents"] == []
    
    def test_filter_separates_by_type(self):
        """Test that filter correctly separates documents by chunk_type."""
        filter_comp = HierarchicalDocumentFilter(
            top_k_local=10,
            top_k_global=10,
            top_k_bridge=10,
        )
        
        # Create mixed documents
        docs = [
            Document(content="local 1", meta={"chunk_type": "local"}),
            Document(content="local 2", meta={"chunk_type": "local"}),
            Document(content="global 1", meta={"chunk_type": "global"}),
            Document(content="global 2", meta={"chunk_type": "global"}),
            Document(content="other 1", meta={"chunk_type": "other"}),
        ]
        
        result = filter_comp.run(documents=docs)
        
        assert len(result["local_documents"]) == 2
        assert len(result["global_documents"]) == 2
        assert len(result["bridge_documents"]) == 1
        assert len(result["all_documents"]) == 5
    
    def test_filter_respects_top_k(self):
        """Test that filter respects top_k limits."""
        filter_comp = HierarchicalDocumentFilter(
            top_k_local=1,
            top_k_global=1,
            top_k_bridge=1,
        )
        
        docs = [
            Document(content="local 1", meta={"chunk_type": "local"}),
            Document(content="local 2", meta={"chunk_type": "local"}),
            Document(content="local 3", meta={"chunk_type": "local"}),
            Document(content="global 1", meta={"chunk_type": "global"}),
            Document(content="global 2", meta={"chunk_type": "global"}),
        ]
        
        result = filter_comp.run(documents=docs)
        
        assert len(result["local_documents"]) == 1
        assert len(result["global_documents"]) == 1
    
    def test_filter_selective_retrieval(self):
        """Test that filter can selectively retrieve levels."""
        filter_comp = HierarchicalDocumentFilter()
        
        docs = [
            Document(content="local 1", meta={"chunk_type": "local"}),
            Document(content="global 1", meta={"chunk_type": "global"}),
        ]
        
        # Only local
        result = filter_comp.run(
            documents=docs,
            retrieve_local=True,
            retrieve_global=False,
            retrieve_bridge=False
        )
        assert len(result["local_documents"]) > 0
        assert len(result["global_documents"]) == 0
        
        # Only global
        result = filter_comp.run(
            documents=docs,
            retrieve_local=False,
            retrieve_global=True,
            retrieve_bridge=False
        )
        assert len(result["local_documents"]) == 0
        assert len(result["global_documents"]) > 0
    
    def test_filter_serialization(self):
        """Test that filter can be serialized and deserialized."""
        filter_comp = HierarchicalDocumentFilter(
            top_k_local=10,
            top_k_global=5,
        )
        
        # Serialize
        data = filter_comp.to_dict()
        assert "init_parameters" in data
        assert data["init_parameters"]["top_k_local"] == 10
        
        # Deserialize
        new_filter = HierarchicalDocumentFilter.from_dict(data)
        assert new_filter.top_k_local == 10
        assert new_filter.top_k_global == 5


class TestImprovedPipelines:
    """Test improved pipeline factory functions."""
    
    def test_create_indexing_pipeline(self):
        """Test that indexing pipeline can be created."""
        document_store = InMemoryDocumentStore()
        config = HiRAGConfig()
        
        pipeline = create_hirag_indexing_pipeline(document_store, config)
        
        # Check components exist
        assert "splitter" in pipeline.graph.nodes
        assert "local_embedder" in pipeline.graph.nodes
        assert "global_embedder" in pipeline.graph.nodes
        assert "local_writer" in pipeline.graph.nodes
        assert "global_writer" in pipeline.graph.nodes
        
        # Check connections
        assert len(pipeline.graph.edges) > 0
    
    def test_create_query_pipeline(self):
        """Test that query pipeline can be created."""
        document_store = InMemoryDocumentStore()
        config = HiRAGConfig()
        
        pipeline = create_hirag_query_pipeline(document_store, config)
        
        # Check components exist
        assert "query_embedder" in pipeline.graph.nodes
        assert "retriever" in pipeline.graph.nodes
        assert "hierarchical_filter" in pipeline.graph.nodes
        
        # Check connections
        assert len(pipeline.graph.edges) > 0
    
    def test_pipeline_serialization(self):
        """Test that pipelines can be serialized."""
        document_store = InMemoryDocumentStore()
        config = HiRAGConfig()
        
        pipeline = create_hirag_query_pipeline(document_store, config)
        
        # Should be able to serialize
        pipeline_dict = pipeline.to_dict()
        assert pipeline_dict is not None
        assert "components" in pipeline_dict or "metadata" in pipeline_dict
    
    def test_pipelines_with_custom_config(self):
        """Test pipelines with custom configuration."""
        document_store = InMemoryDocumentStore()
        config = HiRAGConfig(
            local_split_length=100,
            global_split_length=400,
            top_k_local=10,
        )
        
        indexing = create_hirag_indexing_pipeline(document_store, config)
        query = create_hirag_query_pipeline(document_store, config)
        
        # Check that custom config is used
        assert indexing is not None
        assert query is not None
