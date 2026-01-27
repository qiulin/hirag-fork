"""Main HiRAG pipeline implementation using Haystack."""

from typing import List, Dict, Any, Optional
from pathlib import Path

from haystack import Pipeline, Document
from haystack.components.embedders import (
    SentenceTransformersTextEmbedder,
    SentenceTransformersDocumentEmbedder,
)
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator

from hirag_haystack.retrieval_modes import RetrievalMode
from hirag_haystack.components.hierarchical_splitter import HierarchicalDocumentSplitter
from hirag_haystack.components.hierarchical_retriever import HierarchicalRetriever


class HiRAGPipeline:
    """
    Main HiRAG pipeline that orchestrates hierarchical retrieval and generation.
    
    This pipeline supports multiple retrieval modes:
    - naive: Traditional RAG
    - hi: Full hierarchical retrieval (local + global + bridge)
    - hi_local: Only local knowledge
    - hi_global: Only global knowledge
    - hi_bridge: Only bridge knowledge
    - hi_nobridge: Hierarchical without bridge
    """
    
    def __init__(
        self,
        working_dir: str = "./hirag_working",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "gpt-3.5-turbo",
        enable_hierarchical_mode: bool = True,
        local_split_length: int = 200,
        local_split_overlap: int = 50,
        global_split_length: int = 800,
        global_split_overlap: int = 100,
        top_k_local: int = 5,
        top_k_global: int = 3,
        top_k_bridge: int = 2,
        api_key: Optional[str] = None,
    ):
        """
        Initialize HiRAG pipeline.
        
        Args:
            working_dir: Directory for storing data
            embedding_model: Model for text embeddings
            llm_model: LLM model for generation
            enable_hierarchical_mode: Enable hierarchical retrieval
            local_split_length: Number of units (e.g., words) for local chunks
            local_split_overlap: Overlap for local chunks
            global_split_length: Number of units for global chunks
            global_split_overlap: Overlap for global chunks
            top_k_local: Number of local chunks to retrieve
            top_k_global: Number of global chunks to retrieve
            top_k_bridge: Number of bridge chunks to retrieve
            api_key: API key for LLM (if needed)
        """
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(exist_ok=True, parents=True)
        
        self.enable_hierarchical_mode = enable_hierarchical_mode
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.api_key = api_key
        
        # Initialize document store
        self.document_store = InMemoryDocumentStore()
        
        # Store configuration
        self.config = {
            "local_split_length": local_split_length,
            "local_split_overlap": local_split_overlap,
            "global_split_length": global_split_length,
            "global_split_overlap": global_split_overlap,
            "top_k_local": top_k_local,
            "top_k_global": top_k_global,
            "top_k_bridge": top_k_bridge,
        }
        
        # Initialize pipelines
        self._init_indexing_pipeline()
        self._init_query_pipeline()
    
    def _init_indexing_pipeline(self):
        """Initialize the indexing pipeline for document ingestion."""
        self.indexing_pipeline = Pipeline()
        
        if self.enable_hierarchical_mode:
            # Hierarchical splitting
            splitter = HierarchicalDocumentSplitter(
                local_split_length=self.config["local_split_length"],
                local_split_overlap=self.config["local_split_overlap"],
                global_split_length=self.config["global_split_length"],
                global_split_overlap=self.config["global_split_overlap"],
            )
            self.indexing_pipeline.add_component("splitter", splitter)
            
            # Embedders for local and global documents
            local_embedder = SentenceTransformersDocumentEmbedder(
                model=self.embedding_model
            )
            global_embedder = SentenceTransformersDocumentEmbedder(
                model=self.embedding_model
            )
            
            self.indexing_pipeline.add_component("local_embedder", local_embedder)
            self.indexing_pipeline.add_component("global_embedder", global_embedder)
            
            # Writers for local and global documents
            local_writer = DocumentWriter(document_store=self.document_store)
            global_writer = DocumentWriter(document_store=self.document_store)
            
            self.indexing_pipeline.add_component("local_writer", local_writer)
            self.indexing_pipeline.add_component("global_writer", global_writer)
            
            # Connect components
            self.indexing_pipeline.connect("splitter.local_documents", "local_embedder.documents")
            self.indexing_pipeline.connect("splitter.global_documents", "global_embedder.documents")
            self.indexing_pipeline.connect("local_embedder.documents", "local_writer.documents")
            self.indexing_pipeline.connect("global_embedder.documents", "global_writer.documents")
        else:
            # Simple naive RAG pipeline
            from haystack.components.preprocessors import DocumentSplitter
            
            splitter = DocumentSplitter(split_by="word", split_length=512)
            embedder = SentenceTransformersDocumentEmbedder(model=self.embedding_model)
            writer = DocumentWriter(document_store=self.document_store)
            
            self.indexing_pipeline.add_component("splitter", splitter)
            self.indexing_pipeline.add_component("embedder", embedder)
            self.indexing_pipeline.add_component("writer", writer)
            
            self.indexing_pipeline.connect("splitter.documents", "embedder.documents")
            self.indexing_pipeline.connect("embedder.documents", "writer.documents")
    
    def _init_query_pipeline(self):
        """Initialize the query pipeline for retrieval and generation."""
        self.query_pipeline = Pipeline()
        
        # Query embedder
        query_embedder = SentenceTransformersTextEmbedder(model=self.embedding_model)
        self.query_pipeline.add_component("query_embedder", query_embedder)
        
        if self.enable_hierarchical_mode:
            # Hierarchical retriever
            retriever = HierarchicalRetriever(
                document_store=self.document_store,
                top_k_local=self.config["top_k_local"],
                top_k_global=self.config["top_k_global"],
                top_k_bridge=self.config["top_k_bridge"],
            )
            self.query_pipeline.add_component("retriever", retriever)
            self.query_pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
        else:
            # Simple retriever for naive RAG
            from haystack.components.retrievers import InMemoryEmbeddingRetriever
            
            retriever = InMemoryEmbeddingRetriever(
                document_store=self.document_store,
                top_k=self.config["top_k_local"],
            )
            self.query_pipeline.add_component("retriever", retriever)
            self.query_pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
    
    def insert(self, text: str) -> None:
        """
        Index text into the document store.
        
        Args:
            text: Text to be indexed
        """
        documents = [Document(content=text)]
        self.indexing_pipeline.run({"documents": documents})
    
    def query(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HI,
        generate_answer: bool = True,
    ) -> Dict[str, Any]:
        """
        Query the system with hierarchical retrieval.
        
        Args:
            query: Query string
            mode: Retrieval mode (hi, naive, hi_local, hi_global, hi_bridge, hi_nobridge)
            generate_answer: Whether to generate an answer using LLM
            
        Returns:
            Dictionary containing retrieved documents and optionally generated answer
        """
        # Determine which knowledge levels to retrieve based on mode
        retrieve_local = mode in [
            RetrievalMode.HI,
            RetrievalMode.HI_LOCAL,
            RetrievalMode.HI_NOBRIDGE,
        ]
        retrieve_global = mode in [
            RetrievalMode.HI,
            RetrievalMode.HI_GLOBAL,
            RetrievalMode.HI_NOBRIDGE,
        ]
        retrieve_bridge = mode in [RetrievalMode.HI, RetrievalMode.HI_BRIDGE]
        
        # Run query pipeline
        if self.enable_hierarchical_mode and mode != RetrievalMode.NAIVE:
            result = self.query_pipeline.run({
                "query_embedder": {"text": query},
                "retriever": {
                    "retrieve_local": retrieve_local,
                    "retrieve_global": retrieve_global,
                    "retrieve_bridge": retrieve_bridge,
                },
            })
        else:
            # Naive RAG mode
            result = self.query_pipeline.run({
                "query_embedder": {"text": query},
            })
        
        # Collect all retrieved documents
        documents = []
        if "retriever" in result:
            if "local_documents" in result["retriever"]:
                documents.extend(result["retriever"]["local_documents"])
            if "global_documents" in result["retriever"]:
                documents.extend(result["retriever"]["global_documents"])
            if "bridge_documents" in result["retriever"]:
                documents.extend(result["retriever"]["bridge_documents"])
            if "documents" in result["retriever"]:
                documents.extend(result["retriever"]["documents"])
        
        response = {
            "query": query,
            "mode": mode.value,
            "documents": documents,
        }
        
        if generate_answer:
            # Generate answer from retrieved documents
            answer = self._generate_answer(query, documents)
            response["answer"] = answer
        
        return response
    
    def _generate_answer(self, query: str, documents: List[Document]) -> str:
        """
        Generate an answer using retrieved documents.
        
        Args:
            query: User query
            documents: Retrieved documents
            
        Returns:
            Generated answer
        """
        # Prepare context from documents
        context_parts = []
        for i, doc in enumerate(documents, 1):
            chunk_type = doc.meta.get("chunk_type", "chunk")
            context_parts.append(f"[{chunk_type.upper()} {i}] {doc.content}")
        
        context = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""
        
        # For now, return a simple response without actual LLM generation
        # In production, this would use OpenAIGenerator or similar
        answer = f"Answer based on {len(documents)} retrieved documents (LLM integration pending)"
        
        return answer
