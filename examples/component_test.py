"""
Example: Testing HiRAG components without model downloads.

This example demonstrates the structure and flow of HiRAG without requiring
actual model downloads, focusing on the pipeline architecture.
"""

from haystack import Document
from hirag_haystack.retrieval_modes import RetrievalMode
from hirag_haystack.components.hierarchical_splitter import HierarchicalDocumentSplitter


def test_hierarchical_splitter():
    """Test the hierarchical document splitter."""
    print("="*80)
    print("Testing Hierarchical Document Splitter")
    print("="*80)
    
    # Create a splitter
    splitter = HierarchicalDocumentSplitter(
        local_split_length=50,    # Small chunks for detailed info
        local_split_overlap=10,
        global_split_length=150,  # Larger chunks for context
        global_split_overlap=20,
    )
    
    # Sample document about machine learning
    text = """
    Machine learning is a subset of artificial intelligence that enables systems to learn
    and improve from experience without being explicitly programmed. It focuses on the
    development of computer programs that can access data and use it to learn for themselves.
    
    There are three main types of machine learning: supervised learning, unsupervised learning,
    and reinforcement learning. Supervised learning uses labeled data to train models, while
    unsupervised learning finds patterns in unlabeled data. Reinforcement learning learns
    through trial and error with rewards and punishments.
    
    Common applications of machine learning include image recognition, natural language
    processing, recommendation systems, fraud detection, and autonomous vehicles. The field
    has grown rapidly with the increase in computational power and availability of large datasets.
    """ * 3  # Repeat to have enough text
    
    documents = [Document(content=text)]
    
    # Split into hierarchical chunks
    result = splitter.run(documents=documents)
    
    print(f"\n✓ Document split into hierarchical chunks:")
    print(f"  - Local (detailed) chunks: {len(result['local_documents'])}")
    print(f"  - Global (contextual) chunks: {len(result['global_documents'])}")
    
    # Show examples
    if result['local_documents']:
        print(f"\n  Example local chunk:")
        local_chunk = result['local_documents'][0]
        print(f"    Type: {local_chunk.meta.get('chunk_type')}")
        print(f"    Content preview: {local_chunk.content[:100]}...")
    
    if result['global_documents']:
        print(f"\n  Example global chunk:")
        global_chunk = result['global_documents'][0]
        print(f"    Type: {global_chunk.meta.get('chunk_type')}")
        print(f"    Content length: {len(global_chunk.content)} chars")
    
    return result


def test_retrieval_modes():
    """Test different retrieval modes."""
    print("\n" + "="*80)
    print("Testing Retrieval Modes")
    print("="*80)
    
    modes = [
        (RetrievalMode.NAIVE, "Traditional flat RAG"),
        (RetrievalMode.HI, "Full hierarchical (local + global + bridge)"),
        (RetrievalMode.HI_LOCAL, "Only local knowledge"),
        (RetrievalMode.HI_GLOBAL, "Only global knowledge"),
        (RetrievalMode.HI_BRIDGE, "Only bridge knowledge"),
        (RetrievalMode.HI_NOBRIDGE, "Hierarchical without bridge"),
    ]
    
    print("\n✓ Available retrieval modes:")
    for mode, description in modes:
        print(f"  - {mode.value:15s}: {description}")


def test_pipeline_structure():
    """Test pipeline structure without actual execution."""
    print("\n" + "="*80)
    print("Testing Pipeline Structure")
    print("="*80)
    
    from hirag_haystack import HiRAGPipeline
    
    # Create pipeline with test configuration
    pipeline = HiRAGPipeline(
        working_dir="/tmp/test_hirag_structure",
        enable_hierarchical_mode=True,
        local_split_length=100,
        global_split_length=400,
        top_k_local=5,
        top_k_global=3,
        top_k_bridge=2,
    )
    
    print(f"\n✓ Pipeline created successfully:")
    print(f"  - Hierarchical mode: {pipeline.enable_hierarchical_mode}")
    print(f"  - Document store: {type(pipeline.document_store).__name__}")
    print(f"  - Indexing pipeline: {len(pipeline.indexing_pipeline.graph.nodes)} components")
    print(f"  - Query pipeline: {len(pipeline.query_pipeline.graph.nodes)} components")
    
    # Show indexing pipeline structure
    print(f"\n  Indexing pipeline components:")
    for node_name in pipeline.indexing_pipeline.graph.nodes:
        component = pipeline.indexing_pipeline.graph.nodes[node_name]["instance"]
        print(f"    - {node_name}: {type(component).__name__}")
    
    # Show query pipeline structure
    print(f"\n  Query pipeline components:")
    for node_name in pipeline.query_pipeline.graph.nodes:
        component = pipeline.query_pipeline.graph.nodes[node_name]["instance"]
        print(f"    - {node_name}: {type(component).__name__}")


def main():
    """Run all component tests."""
    print("\n" + "🚀 " + "="*76)
    print("HiRAG Component Testing (No Model Downloads Required)")
    print("="*80 + "\n")
    
    # Test 1: Hierarchical splitter
    test_hierarchical_splitter()
    
    # Test 2: Retrieval modes
    test_retrieval_modes()
    
    # Test 3: Pipeline structure
    test_pipeline_structure()
    
    print("\n" + "="*80)
    print("✅ All component tests completed successfully!")
    print("="*80)
    print("\nNote: To run full end-to-end tests with actual retrieval,")
    print("ensure you have internet connectivity to download embedding models.")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
