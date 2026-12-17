"""Settings, read from APPEALAI_* environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APPEALAI_", env_file=".env", extra="ignore")

    # The URL holds a password, so it stays out of repr.
    database_url: str = Field(default="postgresql://appealai@localhost:5433/appealai", repr=False)

    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "appealai-writer"

    teacher_base_url: str = ""
    teacher_model: str = "gpt-oss-20b"
    teacher_api_key: SecretStr = SecretStr("")
    judge_base_url: str = ""
    judge_model: str = "mistral-small-3.2-24b"
    judge_api_key: SecretStr = SecretStr("")
    # The final evaluation judge, a different model from the filter judge above (evals/judge.py).
    eval_judge_base_url: str = ""
    eval_judge_model: str = "phi-4"
    eval_judge_api_key: SecretStr = SecretStr("")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_enabled: bool = False
    rrf_k: int = 60

    ncbi_api_key: SecretStr = SecretStr("")
    data_dir: Path = Path("data")
    max_input_chars: int = 8000  # per field; keeps the case facts well inside the prompt budget


@lru_cache
def get_settings() -> Settings:
    return Settings()
