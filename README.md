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

## Documentation

- **[API Documentation](API.md)**: Complete API reference for all components
- **[Quick Start](#quick-start)**: Get started quickly with examples
- **[Configuration](#configuration)**: Configure HiRAG for your needs
- **[Examples](#examples)**: Comprehensive usage examples

## Quick Start

```python
from hirag_haystack import HiRAGPipeline, RetrievalMode

# Option 1: Initialize with default settings
pipeline = HiRAGPipeline()

# Option 2: Initialize with custom settings
pipeline = HiRAGPipeline(
    working_dir="./hirag_data",
    enable_hierarchical_mode=True,
    local_split_length=200,     # Number of words for local chunks
    global_split_length=800,    # Number of words for global chunks
    top_k_local=5,
    top_k_global=3,
)

# Option 3: Initialize from YAML config
pipeline = HiRAGPipeline(config_path="./config.yaml")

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

The `examples/` directory contains several usage examples:

### 1. Component Testing (No Internet Required)
```bash
python examples/component_test.py
```
Tests the HiRAG components and pipeline structure without downloading models.

### 2. Configuration Management
```bash
python examples/config_usage.py
```
Demonstrates how to use YAML configuration files and programmatic configuration.

### 3. Basic Usage (Requires Internet)
```bash
python examples/basic_usage.py
```
Complete example with document indexing and querying (requires model downloads).

## Architecture

The implementation consists of several key components:

1. **HierarchicalDocumentSplitter**: Custom Haystack component that splits documents into local and global chunks
2. **HierarchicalRetriever**: Custom retriever that queries at multiple knowledge levels
3. **HiRAGPipeline**: Main pipeline orchestrating indexing and querying
4. **HiRAGConfig**: Configuration management system with YAML support

### Pipeline Flow

**Indexing:**
```
Documents → HierarchicalSplitter → [Local Embedder, Global Embedder] → Document Store
```

**Querying:**
```
Query → Query Embedder → HierarchicalRetriever → Retrieved Documents
```

## Configuration

HiRAG supports flexible configuration through multiple methods:

### 1. YAML Configuration File

Create a `config.yaml` file:

```yaml
# Pipeline settings
working_dir: "./hirag_working"
enable_hierarchical_mode: true

# Model settings
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
llm_model: "gpt-3.5-turbo"

# Document splitting settings (in number of words)
local_split_length: 200
local_split_overlap: 50
global_split_length: 800
global_split_overlap: 100

# Retrieval settings
top_k_local: 5
top_k_global: 3
top_k_bridge: 2
```

Load the configuration:
```python
from hirag_haystack import HiRAGPipeline

pipeline = HiRAGPipeline(config_path="./config.yaml")
```

### 2. Programmatic Configuration

```python
from hirag_haystack import HiRAGPipeline
from hirag_haystack.config import HiRAGConfig

config = HiRAGConfig(
    working_dir="./custom_dir",
    local_split_length=150,
    global_split_length=600,
    top_k_local=4,
)

pipeline = HiRAGPipeline(config=config)
```

### 3. Direct Parameters (Backward Compatible)

```python
pipeline = HiRAGPipeline(
    working_dir="./hirag_data",
    enable_hierarchical_mode=True,
    local_split_length=200,
    global_split_length=800,
)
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
│       ├── config.py                # Configuration management
│       └── components/
│           ├── __init__.py
│           ├── hierarchical_splitter.py    # Hierarchical document splitter
│           └── hierarchical_retriever.py   # Multi-level retriever
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   └── test_hirag.py               # Test suite
├── examples/
│   ├── basic_usage.py              # Basic usage example
│   ├── config_usage.py             # Configuration examples
│   └── component_test.py           # Component testing (no internet)
├── config.yaml                     # Example configuration file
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