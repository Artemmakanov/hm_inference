from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class NaivePurchaseHistoryStore:
    interactions_df: pd.DataFrame

    @classmethod
    def from_parquet(cls, interactions_path: str) -> "NaivePurchaseHistoryStore":
        interactions_df = pd.read_parquet(interactions_path)
        interactions_df["customer_id"] = interactions_df["customer_id"].astype(str)
        interactions_df["article_id"] = interactions_df["article_id"].astype(str)
        return cls(interactions_df=interactions_df)

    def get_purchased_items(self, customer_id: str) -> set[str]:
        user_purchases = self.interactions_df[self.interactions_df["customer_id"] == customer_id]
        return set(user_purchases["article_id"].astype(str).tolist())

