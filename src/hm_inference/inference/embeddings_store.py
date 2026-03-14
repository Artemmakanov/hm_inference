from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class NaiveEmbeddingStore:
    user_embeddings: dict[str, np.ndarray]
    item_ids: np.ndarray
    item_matrix: np.ndarray

    @classmethod
    def from_parquet(cls, user_embeddings_path: str, item_embeddings_path: str) -> "NaiveEmbeddingStore":
        user_df = pd.read_parquet(user_embeddings_path)
        item_df = pd.read_parquet(item_embeddings_path)

        user_df["customer_id"] = user_df["customer_id"].astype(str)
        item_df["article_id"] = item_df["article_id"].astype(str)

        user_vector_cols = [c for c in user_df.columns if c.startswith("f_")]
        item_vector_cols = [c for c in item_df.columns if c.startswith("f_")]

        if not user_vector_cols or not item_vector_cols:
            raise ValueError("Embedding files must contain vector columns prefixed with `f_`.")

        user_embeddings = {
            row.customer_id: row[user_vector_cols].to_numpy(dtype=np.float32)
            for _, row in user_df.iterrows()
        }

        item_ids = item_df["article_id"].to_numpy(dtype=str)
        item_matrix = item_df[item_vector_cols].to_numpy(dtype=np.float32)

        return cls(user_embeddings=user_embeddings, item_ids=item_ids, item_matrix=item_matrix)

    def get_user_embedding(self, customer_id: str) -> np.ndarray | None:
        return self.user_embeddings.get(customer_id)

