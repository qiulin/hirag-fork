"""
Example: Basic usage of HiRAG with Haystack.

This example demonstrates how to use HiRAG for hierarchical retrieval-augmented generation.
"""

from hirag_haystack import HiRAGPipeline, RetrievalMode


def main():
    """Run basic HiRAG example."""
    
    # Initialize HiRAG pipeline
    print("Initializing HiRAG pipeline...")
    pipeline = HiRAGPipeline(
        working_dir="./example_working_dir",
        enable_hierarchical_mode=True,
        local_split_length=100,   # Number of words for local chunks
        global_split_length=400,  # Number of words for global chunks
        top_k_local=3,
        top_k_global=2,
        top_k_bridge=1,
    )
    
    # Sample document about Python
    document = """
    Python is a high-level, interpreted programming language known for its simplicity and readability.
    It was created by Guido van Rossum and first released in 1991. Python emphasizes code readability
    with its use of significant indentation.
    
    Python supports multiple programming paradigms, including structured, object-oriented, and functional
    programming. It has a comprehensive standard library, which provides tools suited to many tasks.
    
    Python is widely used in various domains:
    - Web development (Django, Flask)
    - Data science and machine learning (NumPy, Pandas, Scikit-learn, TensorFlow)
    - Automation and scripting
    - Scientific computing
    - Artificial intelligence
    
    The language features dynamic typing and automatic memory management. Python's syntax allows
    programmers to express concepts in fewer lines of code than would be possible in languages
    such as C++ or Java. This makes Python an excellent choice for beginners while remaining
    powerful enough for expert programmers.
    
    Python has a large and active community that contributes to its extensive ecosystem of
    third-party packages available through the Python Package Index (PyPI).
    """
    
    # Index the document
    print("\nIndexing document...")
    pipeline.insert(document)
    print("Document indexed successfully!")
    
    # Example queries with different retrieval modes
    queries = [
        "What is Python?",
        "What are the main use cases of Python?",
        "Who created Python?",
    ]
    
    modes = [
        (RetrievalMode.HI, "Full Hierarchical"),
        (RetrievalMode.HI_LOCAL, "Local Only"),
        (RetrievalMode.HI_GLOBAL, "Global Only"),
        (RetrievalMode.NAIVE, "Naive RAG"),
    ]
    
    # Test first query with different modes
    print(f"\n{'='*80}")
    print(f"Query: '{queries[0]}'")
    print(f"{'='*80}\n")
    
    for mode, mode_name in modes:
        print(f"\n--- {mode_name} Mode ({mode.value}) ---")
        result = pipeline.query(
            queries[0],
            mode=mode,
            generate_answer=False,
        )
        
        print(f"Retrieved {len(result['documents'])} documents")
        for i, doc in enumerate(result['documents'][:2], 1):  # Show first 2
            chunk_type = doc.meta.get('chunk_type', 'unknown')
            preview = doc.content[:100].replace('\n', ' ')
            print(f"  {i}. [{chunk_type}] {preview}...")
    
    # Test remaining queries with hierarchical mode
    for query in queries[1:]:
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"{'='*80}\n")
        
        result = pipeline.query(
            query,
            mode=RetrievalMode.HI,
            generate_answer=False,
        )
        
        print(f"Retrieved {len(result['documents'])} documents")
        for i, doc in enumerate(result['documents'][:3], 1):  # Show first 3
            chunk_type = doc.meta.get('chunk_type', 'unknown')
            preview = doc.content[:100].replace('\n', ' ')
            print(f"  {i}. [{chunk_type}] {preview}...")
    
    print("\n" + "="*80)
    print("Example completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
