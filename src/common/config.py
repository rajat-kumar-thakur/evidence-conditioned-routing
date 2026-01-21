"""Configuration management for the research project."""

import os
from pathlib import Path
from typing import Optional, Literal

from pydantic import Field
from pydantic_settings import BaseSettings


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()


class Config(BaseSettings):
    """Main configuration class for the project."""

    # ==========================================================================
    # API Keys
    # ==========================================================================
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")

    # ==========================================================================
    # Neo4j Configuration
    # ==========================================================================
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_username: str = Field(default="neo4j", alias="NEO4J_USERNAME")
    neo4j_password: Optional[str] = Field(default=None, alias="NEO4J_PASSWORD")

    # ==========================================================================
    # Model Configuration
    # ==========================================================================
    default_llm_model: str = Field(
        default="gpt-4-turbo-preview", alias="DEFAULT_LLM_MODEL"
    )
    default_embedding_model: str = Field(
        default="text-embedding-3-small", alias="DEFAULT_EMBEDDING_MODEL"
    )

    # ==========================================================================
    # Experiment Settings
    # ==========================================================================
    random_seed: int = Field(default=42, alias="RANDOM_SEED")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ==========================================================================
    # Weights & Biases
    # ==========================================================================
    wandb_api_key: Optional[str] = Field(default=None, alias="WANDB_API_KEY")
    wandb_project: str = Field(default="graphrag-vs-vectorrag", alias="WANDB_PROJECT")
    wandb_entity: Optional[str] = Field(default=None, alias="WANDB_ENTITY")

    # ==========================================================================
    # Paths
    # ==========================================================================
    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def queries_dir(self) -> Path:
        return self.data_dir / "queries"

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings"

    @property
    def experiments_dir(self) -> Path:
        return PROJECT_ROOT / "experiments"

    @property
    def results_dir(self) -> Path:
        return self.experiments_dir / "results"

    @property
    def logs_dir(self) -> Path:
        return self.experiments_dir / "logs"

    @property
    def checkpoints_dir(self) -> Path:
        return self.experiments_dir / "checkpoints"

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


class ExperimentConfig(BaseSettings):
    """Configuration for a specific experiment run."""

    # Experiment identification
    experiment_name: str = "default_experiment"
    experiment_description: str = ""

    # RAG pipeline selection
    pipeline_type: Literal["vector", "graph", "hybrid"] = "vector"

    # ==========================================================================
    # Vector RAG Settings
    # ==========================================================================
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    similarity_threshold: float = 0.7
    vector_db: Literal["faiss", "chroma", "pinecone", "weaviate"] = "faiss"

    # ==========================================================================
    # GraphRAG Settings
    # ==========================================================================
    graph_db: Literal["neo4j", "networkx"] = "networkx"
    max_hops: int = 3
    entity_extraction_method: Literal["spacy", "llm"] = "spacy"
    relation_extraction_method: Literal["spacy", "llm"] = "llm"

    # ==========================================================================
    # LLM Settings
    # ==========================================================================
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4-turbo-preview"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # ==========================================================================
    # Evaluation Settings
    # ==========================================================================
    evaluate_accuracy: bool = True
    evaluate_latency: bool = True
    evaluate_cost: bool = True
    num_runs: int = 3  # For statistical significance

    model_config = {"extra": "ignore"}


def get_config() -> Config:
    """Get the global configuration instance."""
    return Config()


def load_experiment_config(config_path: Path) -> ExperimentConfig:
    """Load experiment configuration from a YAML file."""
    import yaml

    with open(config_path) as f:
        config_dict = yaml.safe_load(f)
    return ExperimentConfig(**config_dict)
