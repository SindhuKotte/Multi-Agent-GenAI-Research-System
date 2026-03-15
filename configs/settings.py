"""
Central configuration loaded from environment variables with sensible defaults.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.2

    # Vector DB
    vector_db: str = "chroma"
    chroma_persist_dir: str = "./data/chroma_db"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Workflow
    max_workflow_iterations: int = 5
    max_research_results: int = 10

    # Paths
    data_dir: Path = Path("./data")
    sample_docs_dir: Path = Path("./data/sample_docs")

    # Logging
    log_level: str = "INFO"


settings = Settings()
