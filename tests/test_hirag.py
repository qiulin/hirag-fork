"""Tests for HiRAG components and pipeline."""

import pytest
from haystack import Document

from hirag_haystack.retrieval_modes import RetrievalMode
from hirag_haystack.pipeline import HiRAGPipeline
from hirag_haystack.components.hierarchical_splitter import HierarchicalDocumentSplitter


class TestRetrievalModes:
    """Test retrieval modes enum."""
    
    def test_retrieval_modes_exist(self):
        """Test that all retrieval modes are defined."""
        assert RetrievalMode.NAIVE == "naive"
        assert RetrievalMode.HI == "hi"
        assert RetrievalMode.HI_LOCAL == "hi_local"
        assert RetrievalMode.HI_GLOBAL == "hi_global"
        assert RetrievalMode.HI_BRIDGE == "hi_bridge"
        assert RetrievalMode.HI_NOBRIDGE == "hi_nobridge"


class TestHierarchicalDocumentSplitter:
    """Test hierarchical document splitter component."""
    
    def test_splitter_initialization(self):
        """Test that splitter can be initialized."""
        splitter = HierarchicalDocumentSplitter(
            local_split_length=100,
            global_split_length=300,
        )
        assert splitter.local_split_length == 100
        assert splitter.global_split_length == 300
    
    def test_splitter_creates_two_outputs(self):
        """Test that splitter creates local and global documents."""
        splitter = HierarchicalDocumentSplitter(
            local_split_length=50,
            local_split_overlap=10,
            global_split_length=150,
            global_split_overlap=20,
        )
        
        text = "This is a test document. " * 20  # Create longer text
        documents = [Document(content=text)]
        
        result = splitter.run(documents=documents)
        
        assert "local_documents" in result
        assert "global_documents" in result
        assert len(result["local_documents"]) > 0
        assert len(result["global_documents"]) > 0
    
    def test_splitter_adds_metadata(self):
        """Test that splitter adds chunk_type metadata."""
        splitter = HierarchicalDocumentSplitter(
            local_split_length=100,
            local_split_overlap=20,
            global_split_length=300,
            global_split_overlap=50,
        )
        
        text = "This is a test document. " * 50
        documents = [Document(content=text)]
        
        result = splitter.run(documents=documents)
        
        # Check local documents have correct metadata
        for doc in result["local_documents"]:
            assert doc.meta.get("chunk_type") == "local"
        
        # Check global documents have correct metadata
        for doc in result["global_documents"]:
            assert doc.meta.get("chunk_type") == "global"
    
    def test_splitter_serialization(self):
        """Test that splitter can be serialized and deserialized."""
        splitter = HierarchicalDocumentSplitter(
            local_split_length=100,
            global_split_length=300,
        )
        
        # Serialize
        data = splitter.to_dict()
        assert "init_parameters" in data
        assert data["init_parameters"]["local_split_length"] == 100
        
        # Deserialize
        new_splitter = HierarchicalDocumentSplitter.from_dict(data)
        assert new_splitter.local_split_length == 100
        assert new_splitter.global_split_length == 300


class TestHiRAGPipeline:
    """Test main HiRAG pipeline."""
    
    def test_pipeline_initialization(self):
        """Test that pipeline can be initialized."""
        pipeline = HiRAGPipeline(
            working_dir="/tmp/test_hirag",
            enable_hierarchical_mode=True,
        )
        assert pipeline.enable_hierarchical_mode is True
        assert pipeline.document_store is not None
    
    def test_pipeline_insert(self):
        """Test that documents can be inserted."""
        pipeline = HiRAGPipeline(
            working_dir="/tmp/test_hirag_insert",
            enable_hierarchical_mode=True,
        )
        
        # This should not raise an error
        text = "This is a test document for indexing. " * 10
        pipeline.insert(text)
        
        # Check that documents were added to store
        assert pipeline.document_store.count_documents() > 0
    
    def test_pipeline_query_hierarchical(self):
        """Test hierarchical query."""
        pipeline = HiRAGPipeline(
            working_dir="/tmp/test_hirag_query",
            enable_hierarchical_mode=True,
        )
        
        # Insert some data
        text = "Python is a programming language. It is widely used for data science. " * 5
        pipeline.insert(text)
        
        # Query with hierarchical mode
        result = pipeline.query(
            "What is Python?",
            mode=RetrievalMode.HI,
            generate_answer=False,
        )
        
        assert "query" in result
        assert "mode" in result
        assert "documents" in result
        assert result["mode"] == "hi"
    
    def test_pipeline_query_naive(self):
        """Test naive RAG query."""
        pipeline = HiRAGPipeline(
            working_dir="/tmp/test_hirag_naive",
            enable_hierarchical_mode=False,
        )
        
        # Insert some data
        text = "Machine learning is a subset of AI. " * 5
        pipeline.insert(text)
        
        # Query with naive mode
        result = pipeline.query(
            "What is machine learning?",
            mode=RetrievalMode.NAIVE,
            generate_answer=False,
        )
        
        assert "query" in result
        assert "documents" in result
    
    def test_pipeline_different_modes(self):
        """Test that different retrieval modes work."""
        pipeline = HiRAGPipeline(
            working_dir="/tmp/test_hirag_modes",
            enable_hierarchical_mode=True,
        )
        
        # Insert data
        text = "Artificial Intelligence is transforming many industries. " * 10
        pipeline.insert(text)
        
        # Test different modes
        modes = [
            RetrievalMode.HI,
            RetrievalMode.HI_LOCAL,
            RetrievalMode.HI_GLOBAL,
            RetrievalMode.HI_NOBRIDGE,
        ]
        
        for mode in modes:
            result = pipeline.query(
                "What is AI?",
                mode=mode,
                generate_answer=False,
            )
            assert result["mode"] == mode.value
