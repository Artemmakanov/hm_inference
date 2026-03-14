from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from hm_inference.inference.embeddings_store import NaiveEmbeddingStore
from hm_inference.inference.purchase_history_store import NaivePurchaseHistoryStore
from hm_inference.inference.schemas import RecommendationItem


@dataclass(slots=True, frozen=True)
class RecommendationStageTimings:
    embedding_ms: float
    model_ms: float
    history_ms: float
    postprocess_ms: float
    total_ms: float


@dataclass(slots=True)
class RecommendationResult:
    recommendations: list[RecommendationItem]
    timings: RecommendationStageTimings


@dataclass(slots=True)
class NaiveDotProductRanker:
    embedding_store: NaiveEmbeddingStore
    purchase_history_store: NaivePurchaseHistoryStore

    def recommend(self, customer_id: str, top_k: int, exclude_purchased: bool) -> list[RecommendationItem]:
        return self.recommend_with_timings(
            customer_id=customer_id,
            top_k=top_k,
            exclude_purchased=exclude_purchased,
        ).recommendations

    def recommend_with_timings(
        self,
        customer_id: str,
        top_k: int,
        exclude_purchased: bool,
    ) -> RecommendationResult:
        total_started = perf_counter()

        embedding_started = perf_counter()
        user_vector = self.embedding_store.get_user_embedding(customer_id)
        embedding_ms = (perf_counter() - embedding_started) * 1000.0
        if user_vector is None:
            total_ms = (perf_counter() - total_started) * 1000.0
            return RecommendationResult(
                recommendations=[],
                timings=RecommendationStageTimings(
                    embedding_ms=embedding_ms,
                    model_ms=0.0,
                    history_ms=0.0,
                    postprocess_ms=0.0,
                    total_ms=total_ms,
                ),
            )

        model_started = perf_counter()
        scores = self.embedding_store.item_matrix @ user_vector
        model_ms = (perf_counter() - model_started) * 1000.0

        purchased_items = set()
        history_ms = 0.0
        if exclude_purchased:
            history_started = perf_counter()
            purchased_items = self.purchase_history_store.get_purchased_items(customer_id)
            history_ms = (perf_counter() - history_started) * 1000.0

        postprocess_started = perf_counter()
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

        postprocess_ms = (perf_counter() - postprocess_started) * 1000.0
        total_ms = (perf_counter() - total_started) * 1000.0

        return RecommendationResult(
            recommendations=results,
            timings=RecommendationStageTimings(
                embedding_ms=embedding_ms,
                model_ms=model_ms,
                history_ms=history_ms,
                postprocess_ms=postprocess_ms,
                total_ms=total_ms,
            ),
        )

