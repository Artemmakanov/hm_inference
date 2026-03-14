from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hm_inference.inference.embeddings_store import NaiveEmbeddingStore
from hm_inference.inference.purchase_history_store import NaivePurchaseHistoryStore
from hm_inference.inference.schemas import RecommendationItem


@dataclass(slots=True)
class NaiveDotProductRanker:
    embedding_store: NaiveEmbeddingStore
    purchase_history_store: NaivePurchaseHistoryStore

    def recommend(self, customer_id: str, top_k: int, exclude_purchased: bool) -> list[RecommendationItem]:
        user_vector = self.embedding_store.get_user_embedding(customer_id)
        if user_vector is None:
            return []

        scores = self.embedding_store.item_matrix @ user_vector

        purchased_items = set()
        if exclude_purchased:
            purchased_items = self.purchase_history_store.get_purchased_items(customer_id)

        sorted_idx = np.argsort(-scores)

        results: list[RecommendationItem] = []
        rank = 1
        for idx in sorted_idx:
            article_id = str(self.embedding_store.item_ids[idx])
            if exclude_purchased and article_id in purchased_items:
                continue

            results.append(
                RecommendationItem(
                    article_id=article_id,
                    score=float(scores[idx]),
                    rank=rank,
                )
            )
            rank += 1

            if len(results) >= top_k:
                break

        return results

