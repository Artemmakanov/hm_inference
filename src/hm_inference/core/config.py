from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="HM_",
    )

    app_name: str = "hm-inference-naive"
    app_env: str = "dev"

    transactions_parquet: Path = Path("data/processed/transactions_train.parquet")
    user_embeddings_parquet: Path = Path("data/artifacts/naive_user_embeddings.parquet")
    item_embeddings_parquet: Path = Path("data/artifacts/naive_item_embeddings.parquet")

    host: str = "0.0.0.0"
    port: int = 8000
    top_k_default: int = 10


settings = Settings()

