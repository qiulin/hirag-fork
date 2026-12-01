"""
Example: Using improved HiRAG architecture (Haystack best practices).

This example demonstrates the recommended way to use HiRAG following
Haystack best practices with factory functions.
"""

from haystack import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore

from hirag_haystack.pipelines import (
    create_hirag_indexing_pipeline,
    create_hirag_query_pipeline
)
from hirag_haystack.config import HiRAGConfig


def main():
    """Demonstrate improved HiRAG usage following Haystack best practices."""
    
    print("="*80)
    print("HiRAG with Haystack Best Practices")
    print("="*80)
    
    # 1. Create document store (can be any Haystack document store)
    print("\n1. Creating document store...")
    document_store = InMemoryDocumentStore()
    
    # 2. Configure HiRAG
    print("2. Configuring HiRAG...")
    config = HiRAGConfig(
        local_split_length=100,
        global_split_length=400,
        top_k_local=3,
        top_k_global=2,
        top_k_bridge=1,
    )
    
    # 3. Create indexing pipeline (standard Haystack Pipeline)
    print("3. Creating indexing pipeline...")
    indexing_pipeline = create_hirag_indexing_pipeline(
        document_store=document_store,
        config=config
    )
    
    print(f"   Pipeline components: {list(indexing_pipeline.graph.nodes.keys())}")
    
    # 4. Create query pipeline (standard Haystack Pipeline)
    print("4. Creating query pipeline...")
    query_pipeline = create_hirag_query_pipeline(
        document_store=document_store,
        config=config
    )
    
    print(f"   Pipeline components: {list(query_pipeline.graph.nodes.keys())}")
    
    # 5. Index documents using standard Haystack Pipeline.run()
    print("\n5. Indexing documents...")
    doc_text = """
    Machine learning is a subset of artificial intelligence that enables systems to learn
    from data and improve their performance over time without being explicitly programmed.
    It uses algorithms and statistical models to identify patterns in data.
    
    There are three main types of machine learning: supervised learning, where models learn
    from labeled data; unsupervised learning, where models find patterns in unlabeled data;
    and reinforcement learning, where models learn through trial and error.
    
    Applications of machine learning include image recognition, natural language processing,
    recommendation systems, fraud detection, autonomous vehicles, and medical diagnosis.
    The field has grown rapidly with advances in computing power and data availability.
    """ * 2
    
    documents = [Document(content=doc_text)]
    indexing_result = indexing_pipeline.run({"documents": documents})
    
    print(f"   ✓ Indexed documents")
    print(f"   Local documents written: {indexing_result['local_writer']['documents_written']}")
    print(f"   Global documents written: {indexing_result['global_writer']['documents_written']}")
    
    # 6. Query using standard Haystack Pipeline.run()
    print("\n6. Querying with hierarchical retrieval...")
    query = "What is machine learning?"
    
    # Full hierarchical retrieval
    result = query_pipeline.run({
        "query_embedder": {"text": query},
        "hierarchical_filter": {
            "retrieve_local": True,
            "retrieve_global": True,
            "retrieve_bridge": True
        }
    })
    
    # Access hierarchical results
    local_docs = result["hierarchical_filter"]["local_documents"]
    global_docs = result["hierarchical_filter"]["global_documents"]
    bridge_docs = result["hierarchical_filter"]["bridge_documents"]
    all_docs = result["hierarchical_filter"]["all_documents"]
    
    print(f"\n   Results for query: '{query}'")
    print(f"   ├── Local documents: {len(local_docs)}")
    print(f"   ├── Global documents: {len(global_docs)}")
    print(f"   ├── Bridge documents: {len(bridge_docs)}")
    print(f"   └── Total documents: {len(all_docs)}")
    
    # Show sample document
    if local_docs:
        print(f"\n   Sample local document:")
        doc = local_docs[0]
        print(f"   Type: {doc.meta.get('chunk_type')}")
        print(f"   Preview: {doc.content[:100]}...")
    
    # 7. Query with different retrieval modes
    print("\n7. Testing different retrieval modes...")
    
    modes = [
        ("Local only", {"retrieve_local": True, "retrieve_global": False, "retrieve_bridge": False}),
        ("Global only", {"retrieve_local": False, "retrieve_global": True, "retrieve_bridge": False}),
        ("No bridge", {"retrieve_local": True, "retrieve_global": True, "retrieve_bridge": False}),
    ]
    
    for mode_name, params in modes:
        result = query_pipeline.run({
            "query_embedder": {"text": query},
            "hierarchical_filter": params
        })
        all_docs = result["hierarchical_filter"]["all_documents"]
        print(f"   {mode_name}: {len(all_docs)} documents")
    
    # 8. Demonstrate Haystack Pipeline features
    print("\n8. Using standard Haystack Pipeline features...")
    
    # Serialize pipeline
    print("   ✓ Pipelines can be serialized with .to_dict()")
    pipeline_dict = query_pipeline.to_dict()
    print(f"   Pipeline dict has {len(pipeline_dict)} keys")
    
    # Get pipeline info
    print("   ✓ Pipelines have standard methods:")
    print(f"   - Components: {len(query_pipeline.graph.nodes)}")
    print(f"   - Connections: {len(query_pipeline.graph.edges)}")
    
    # 9. Show integration with other Haystack components
    print("\n9. Easy integration with Haystack ecosystem...")
    print("   ✓ Can add OpenAIGenerator for answer generation")
    print("   ✓ Can add PromptBuilder for custom prompts")
    print("   ✓ Can use with any Haystack DocumentStore")
    print("   ✓ Compatible with Haystack visualization tools")
    
    print("\n" + "="*80)
    print("✅ Example completed successfully!")
    print("="*80)
    print("\nKey improvements following Haystack best practices:")
    print("1. Uses standard Haystack Pipeline (not wrapped)")
    print("2. Components are stateless and composable")
    print("3. Works with any Haystack DocumentStore")
    print("4. Full access to Haystack features (serialization, visualization)")
    print("5. Easy to integrate with other Haystack components")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
