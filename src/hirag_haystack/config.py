"""Configuration management for HiRAG."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class HiRAGConfig:
    """Configuration for HiRAG pipeline."""
    
    # Pipeline settings
    working_dir: str = "./hirag_working"
    enable_hierarchical_mode: bool = True
    
    # Model settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "gpt-3.5-turbo"
    api_key: Optional[str] = None
    
    # Document splitting settings
    local_split_length: int = 200
    local_split_overlap: int = 50
    global_split_length: int = 800
    global_split_overlap: int = 100
    split_by: str = "word"
    
    # Retrieval settings
    top_k_local: int = 5
    top_k_global: int = 3
    top_k_bridge: int = 2
    
    @classmethod
    def from_yaml(cls, path: str) -> "HiRAGConfig":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)


# Default configuration
DEFAULT_CONFIG = HiRAGConfig()
