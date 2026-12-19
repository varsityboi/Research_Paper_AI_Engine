from pathlib import Path
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the Research Paper AI Engine."""

    # --- API Credentials ---
    gemini_api_key: SecretStr = Field(
        ...,
        description="Google AI Studio API key (loaded from .env)",
    )

    # --- Model Selection ---
    llm_model: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    # --- Chunking Hyperparameters ---
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)

    # --- Retrieval Hyperparameters ---
    top_k: int = Field(default=5, ge=1, le=50)

    # --- Local Project Paths ---
    data_dir: Path = Path("data")
    storage_dir: Path = Path("storage")

    # Tell Pydantic where to load environment variables from
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        return self


# Single shared instance imported across the whole codebase
settings = Settings()


if __name__ == "__main__":
    print("Config loaded successfully!")
    print(f"  LLM Model:        {settings.llm_model}")
    print(f"  Embedding Model:  {settings.embedding_model} ({settings.embedding_dimensions} dims)")
    print(f"  Chunking:         size={settings.chunk_size}, overlap={settings.chunk_overlap}")
    print(f"  Top-K Retrieval:  {settings.top_k}")
    print(f"  API Key (masked): {settings.gemini_api_key}")