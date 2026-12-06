"""Configuration management using pydantic-settings."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Free-tier hosted API keys (optional; local fallbacks are used when absent)
    groq_api_key: SecretStr | None = Field(default=None)
    gemini_api_key: SecretStr | None = Field(default=None)
    ncbi_api_key: SecretStr | None = Field(default=None)

    # Local Ollama settings
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_text_model: str = Field(default="llama3.1:8b")
    ollama_vision_model: str = Field(default="llava")

    # Hosted model identifiers
    groq_model: str = Field(default="openai/gpt-oss-120b")
    gemini_model: str = Field(default="gemini-2.0-flash")

    # Execution & safety bounds
    prefer_local: bool = Field(default=False)
    max_verification_loops: int = Field(default=2, ge=1, le=5)
    request_timeout_s: float = Field(default=20.0, gt=0.0)
    max_retries: int = Field(default=3, ge=1, le=6)
    use_cache: bool = Field(default=True)

    # Paths
    cache_dir: Path = Field(default=Path("data/cache"))
    reference_ranges_path: Path = Field(default=Path("config/reference_ranges.json"))

    @property
    def pubmed_rate_limit_per_sec(self) -> float:
        """NCBI allows 10 req/s with an API key, 3 req/s without."""
        return 10.0 if self.ncbi_api_key and self.ncbi_api_key.get_secret_value() else 3.0


def get_settings() -> Settings:
    """Return a validated Settings instance."""
    return Settings()
