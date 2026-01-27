# HiRAG API Documentation

## Table of Contents

- [HiRAGPipeline](#hiragpipeline)
- [HiRAGConfig](#hiragconfig)
- [RetrievalMode](#retrievalmode)
- [HierarchicalDocumentSplitter](#hierarchicaldocumentsplitter)
- [HierarchicalRetriever](#hierarchicalretriever)

## HiRAGPipeline

Main pipeline class for HiRAG implementation.

### Constructor

```python
HiRAGPipeline(
    config: Optional[HiRAGConfig] = None,
    config_path: Optional[str] = None,
    **kwargs
)
```

**Parameters:**
- `config`: HiRAGConfig object with settings
- `config_path`: Path to YAML configuration file
- `**kwargs`: Override specific configuration values (backward compatible)

**Example:**
```python
from hirag_haystack import HiRAGPipeline

# With default settings
pipeline = HiRAGPipeline()

# With kwargs
pipeline = HiRAGPipeline(
    working_dir="./data",
    local_split_length=150
)

# With config file
pipeline = HiRAGPipeline(config_path="./config.yaml")
```

### Methods

#### `insert(text: str) -> None`

Index text into the document store.

**Parameters:**
- `text`: Text content to be indexed

**Example:**
```python
pipeline.insert("Your document text here...")
```

#### `query(query: str, mode: RetrievalMode, generate_answer: bool) -> Dict[str, Any]`

Query the system with hierarchical retrieval.

**Parameters:**
- `query`: Query string
- `mode`: Retrieval mode (RetrievalMode enum)
- `generate_answer`: Whether to generate an answer using LLM (default: True)

**Returns:**
Dictionary containing:
- `query`: The original query
- `mode`: The retrieval mode used
- `documents`: List of retrieved documents
- `answer`: Generated answer (if `generate_answer=True`)

**Example:**
```python
from hirag_haystack.retrieval_modes import RetrievalMode

result = pipeline.query(
    "What is machine learning?",
    mode=RetrievalMode.HI,
    generate_answer=False
)

for doc in result['documents']:
    print(f"[{doc.meta['chunk_type']}] {doc.content}")
```

---

## HiRAGConfig

Configuration class for HiRAG pipeline.

### Constructor

```python
HiRAGConfig(
    working_dir: str = "./hirag_working",
    enable_hierarchical_mode: bool = True,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    llm_model: str = "gpt-3.5-turbo",
    api_key: Optional[str] = None,
    local_split_length: int = 200,
    local_split_overlap: int = 50,
    global_split_length: int = 800,
    global_split_overlap: int = 100,
    split_by: str = "word",
    top_k_local: int = 5,
    top_k_global: int = 3,
    top_k_bridge: int = 2,
)
```

### Methods

#### `from_yaml(path: str) -> HiRAGConfig`

Load configuration from YAML file (class method).

**Example:**
```python
from hirag_haystack.config import HiRAGConfig

config = HiRAGConfig.from_yaml("./config.yaml")
```

#### `to_yaml(path: str) -> None`

Save configuration to YAML file.

**Example:**
```python
config = HiRAGConfig(working_dir="./custom")
config.to_yaml("./my_config.yaml")
```

#### `to_dict() -> Dict[str, Any]`

Convert configuration to dictionary.

---

## RetrievalMode

Enum defining available retrieval modes.

### Values

- `RetrievalMode.NAIVE`: Traditional flat RAG with simple retrieval
- `RetrievalMode.HI`: Full hierarchical retrieval (local + global + bridge)
- `RetrievalMode.HI_LOCAL`: Only local knowledge retrieval
- `RetrievalMode.HI_GLOBAL`: Only global knowledge retrieval
- `RetrievalMode.HI_BRIDGE`: Only bridge knowledge retrieval
- `RetrievalMode.HI_NOBRIDGE`: Hierarchical without bridge knowledge

**Example:**
```python
from hirag_haystack.retrieval_modes import RetrievalMode

# Use in query
result = pipeline.query("What is AI?", mode=RetrievalMode.HI)
```

---

## HierarchicalDocumentSplitter

Custom Haystack component for splitting documents into hierarchical chunks.

### Constructor

```python
HierarchicalDocumentSplitter(
    local_split_length: int = 200,
    local_split_overlap: int = 50,
    global_split_length: int = 800,
    global_split_overlap: int = 100,
    split_by: str = "word",
)
```

**Parameters:**
- `local_split_length`: Number of units (e.g., words) for local chunks
- `local_split_overlap`: Overlap between local chunks
- `global_split_length`: Number of units for global chunks
- `global_split_overlap`: Overlap between global chunks
- `split_by`: Split by 'word', 'sentence', or 'passage'

### Methods

#### `run(documents: List[Document]) -> Dict[str, Any]`

Split documents into local and global hierarchical chunks.

**Returns:**
Dictionary with keys:
- `local_documents`: List of local (detailed) document chunks
- `global_documents`: List of global (contextual) document chunks

**Example:**
```python
from haystack import Document
from hirag_haystack.components.hierarchical_splitter import HierarchicalDocumentSplitter

splitter = HierarchicalDocumentSplitter(
    local_split_length=100,
    global_split_length=400
)

docs = [Document(content="Your text here...")]
result = splitter.run(documents=docs)

print(f"Local chunks: {len(result['local_documents'])}")
print(f"Global chunks: {len(result['global_documents'])}")
```

---

## HierarchicalRetriever

Custom Haystack component for multi-level retrieval.

### Constructor

```python
HierarchicalRetriever(
    document_store: DocumentStore,
    top_k_local: int = 5,
    top_k_global: int = 3,
    top_k_bridge: int = 2,
)
```

**Parameters:**
- `document_store`: Document store containing indexed documents
- `top_k_local`: Number of local chunks to retrieve
- `top_k_global`: Number of global chunks to retrieve
- `top_k_bridge`: Number of bridge chunks to retrieve

### Methods

#### `run(query_embedding: List[float], retrieve_local: bool, retrieve_global: bool, retrieve_bridge: bool) -> Dict[str, Any]`

Retrieve documents at different hierarchical levels.

**Parameters:**
- `query_embedding`: Embedding vector of the query
- `retrieve_local`: Whether to retrieve local knowledge
- `retrieve_global`: Whether to retrieve global knowledge
- `retrieve_bridge`: Whether to retrieve bridge knowledge

**Returns:**
Dictionary with keys:
- `local_documents`: Retrieved local documents
- `global_documents`: Retrieved global documents
- `bridge_documents`: Retrieved bridge documents

---

## Complete Example

```python
from hirag_haystack import HiRAGPipeline, RetrievalMode
from hirag_haystack.config import HiRAGConfig

# Configure pipeline
config = HiRAGConfig(
    working_dir="./my_hirag",
    local_split_length=150,
    global_split_length=600,
    top_k_local=4,
    top_k_global=2,
)

# Initialize
pipeline = HiRAGPipeline(config=config)

# Index documents
pipeline.insert("""
Machine learning is a subset of AI that enables systems to learn from data.
It includes supervised learning, unsupervised learning, and reinforcement learning.
Applications include image recognition, NLP, and recommendation systems.
""")

# Query with different modes
for mode in [RetrievalMode.HI, RetrievalMode.HI_LOCAL, RetrievalMode.NAIVE]:
    result = pipeline.query(
        "What is machine learning?",
        mode=mode,
        generate_answer=False
    )
    print(f"\n{mode.value}: {len(result['documents'])} documents retrieved")
```
