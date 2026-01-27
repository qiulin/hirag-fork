"""
Example: Using HiRAG with configuration file.

This example demonstrates how to use HiRAG with a YAML configuration file.
"""

from hirag_haystack import HiRAGPipeline, RetrievalMode
from hirag_haystack.config import HiRAGConfig


def main():
    """Run HiRAG example with configuration file."""
    
    # Example 1: Load from YAML file
    print("="*80)
    print("Example 1: Load configuration from YAML file")
    print("="*80)
    
    pipeline = HiRAGPipeline(config_path="./config.yaml")
    print(f"✓ Pipeline initialized from config.yaml")
    print(f"  - Working dir: {pipeline.working_dir}")
    print(f"  - Hierarchical mode: {pipeline.enable_hierarchical_mode}")
    print(f"  - Embedding model: {pipeline.embedding_model}")
    
    # Example 2: Create config programmatically
    print("\n" + "="*80)
    print("Example 2: Create configuration programmatically")
    print("="*80)
    
    config = HiRAGConfig(
        working_dir="./custom_working_dir",
        enable_hierarchical_mode=True,
        local_split_length=150,
        global_split_length=600,
        top_k_local=4,
    )
    
    pipeline2 = HiRAGPipeline(config=config)
    print(f"✓ Pipeline initialized with custom config")
    print(f"  - Local split length: {pipeline2.config['local_split_length']}")
    print(f"  - Global split length: {pipeline2.config['global_split_length']}")
    print(f"  - Top K local: {pipeline2.config['top_k_local']}")
    
    # Example 3: Use default config with overrides
    print("\n" + "="*80)
    print("Example 3: Use default config with kwargs overrides")
    print("="*80)
    
    pipeline3 = HiRAGPipeline(
        working_dir="./override_dir",
        top_k_local=10,
        enable_hierarchical_mode=False,
    )
    print(f"✓ Pipeline initialized with overrides")
    print(f"  - Working dir: {pipeline3.working_dir}")
    print(f"  - Hierarchical mode: {pipeline3.enable_hierarchical_mode}")
    print(f"  - Top K local: {pipeline3.config['top_k_local']}")
    
    # Example 4: Save configuration to file
    print("\n" + "="*80)
    print("Example 4: Save configuration to file")
    print("="*80)
    
    custom_config = HiRAGConfig(
        working_dir="./saved_config_dir",
        local_split_length=100,
        global_split_length=500,
    )
    
    custom_config.to_yaml("./custom_config.yaml")
    print(f"✓ Configuration saved to custom_config.yaml")
    
    # Load it back
    loaded_pipeline = HiRAGPipeline(config_path="./custom_config.yaml")
    print(f"✓ Pipeline initialized from custom_config.yaml")
    print(f"  - Local split length: {loaded_pipeline.config['local_split_length']}")
    print(f"  - Global split length: {loaded_pipeline.config['global_split_length']}")
    
    print("\n" + "="*80)
    print("Configuration examples completed!")
    print("="*80)


if __name__ == "__main__":
    main()
