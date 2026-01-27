# HiRAG with Haystack

A hierarchical retrieval-augmented generation (RAG) implementation using the [Haystack](https://github.com/deepset-ai/haystack) framework, inspired by [HiRAG](https://github.com/hhy-huang/HiRAG).

## Overview

HiRAG (Hierarchical Retrieval-Augmented Generation) is an advanced RAG approach that retrieves information at multiple hierarchical levels:

- **Local Knowledge**: Detailed, specific chunks of information
- **Global Knowledge**: High-level, contextual information  
- **Bridge Knowledge**: Connections between local and global information

This implementation leverages Haystack's pipeline architecture and components to provide a clean, modular, and extensible implementation of hierarchical RAG.

## Features

- 🏗️ **Hierarchical Document Splitting**: Automatically splits documents into local (detailed) and global (contextual) chunks
- 🔍 **Multi-Level Retrieval**: Retrieves information at local, global, and bridge levels
- 🎯 **Multiple Retrieval Modes**: 
  - `naive`: Traditional flat RAG
  - `hi`: Full hierarchical retrieval (local + global + bridge)
  - `hi_local`: Only local knowledge
  - `hi_global`: Only global knowledge  
  - `hi_bridge`: Only bridge knowledge
  - `hi_nobridge`: Hierarchical without bridge knowledge
- 🔧 **Built on Haystack**: Leverages Haystack's robust components and pipeline architecture
- 🧪 **Test-Driven Development**: Comprehensive test suite included

## Installation

```bash
# Clone the repository
git clone https://github.com/qiulin/hirag-fork.git
cd hirag-fork

# Install dependencies
pip install -r requirements.txt

# Install in editable mode for development
pip install -e .
```

## Quick Start

```python
from hirag_haystack import HiRAGPipeline, RetrievalMode

# Initialize the pipeline
pipeline = HiRAGPipeline(
    working_dir="./hirag_data",
    enable_hierarchical_mode=True,
    local_chunk_size=512,
    global_chunk_size=2048,
)

# Index documents
text = "Your document text here..."
pipeline.insert(text)

# Query with hierarchical retrieval
result = pipeline.query(
    "Your question here?",
    mode=RetrievalMode.HI,
    generate_answer=False,
)

# Access retrieved documents
for doc in result['documents']:
    chunk_type = doc.meta.get('chunk_type', 'unknown')
    print(f"[{chunk_type}] {doc.content}")
```

## Examples

See the `examples/` directory for complete usage examples:

```bash
# Run the basic usage example
python examples/basic_usage.py
```

## Architecture

The implementation consists of several key components:

1. **HierarchicalDocumentSplitter**: Custom Haystack component that splits documents into local and global chunks
2. **HierarchicalRetriever**: Custom retriever that queries at multiple knowledge levels
3. **HiRAGPipeline**: Main pipeline orchestrating indexing and querying

### Pipeline Flow

**Indexing:**
```
Documents → HierarchicalSplitter → [Local Embedder, Global Embedder] → Document Store
```

**Querying:**
```
Query → Query Embedder → HierarchicalRetriever → Retrieved Documents
```

## Development

### Running Tests

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=hirag_haystack --cov-report=html
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code  
ruff src/ tests/

# Type checking
mypy src/
```

## Comparison with Original HiRAG

| Feature | Original HiRAG | This Implementation |
|---------|---------------|---------------------|
| Framework | Custom/nano-graphrag | Haystack 2.0+ |
| Document Store | Custom graph DB | Haystack document stores (extensible) |
| Embeddings | Custom | Sentence Transformers via Haystack |
| Pipeline | Custom | Haystack Pipeline |
| Modularity | Monolithic | Component-based |
| Extensibility | Limited | High (Haystack ecosystem) |

## Project Structure

```
hirag-fork/
├── src/
│   └── hirag_haystack/
│       ├── __init__.py
│       ├── pipeline.py              # Main HiRAG pipeline
│       ├── retrieval_modes.py       # Retrieval mode definitions
│       └── components/
│           ├── __init__.py
│           ├── hierarchical_splitter.py    # Hierarchical document splitter
│           └── hierarchical_retriever.py   # Multi-level retriever
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   └── test_hirag.py               # Test suite
├── examples/
│   └── basic_usage.py              # Example usage
├── pyproject.toml                  # Project configuration
├── requirements.txt                # Core dependencies
├── requirements-dev.txt            # Development dependencies
└── README.md                       # This file
```

## References

- [HiRAG Paper](https://arxiv.org/abs/2503.10150): Retrieval-Augmented Generation with Hierarchical Knowledge
- [HiRAG Repository](https://github.com/hhy-huang/HiRAG): Original implementation
- [Haystack](https://github.com/deepset-ai/haystack): The framework powering this implementation
- [Haystack Documentation](https://docs.haystack.deepset.ai/): Learn more about Haystack

## License

Apache-2.0

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgements

- Original HiRAG paper and implementation by Huang et al.
- Haystack framework by deepset
- nano-graphrag for GraphRAG inspiration