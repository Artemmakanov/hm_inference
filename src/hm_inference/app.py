from __future__ import annotations

import logging

from fastapi import FastAPI

from hm_inference.api.routes import router
from hm_inference.core.config import settings
from hm_inference.inference.embeddings_store import NaiveEmbeddingStore
from hm_inference.inference.purchase_history_store import NaivePurchaseHistoryStore
from hm_inference.inference.ranker import NaiveDotProductRanker
from hm_inference.observability.metrics import setup_metrics

logger = logging.getLogger(__name__)

ranker: NaiveDotProductRanker | None = None


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name)
    app.include_router(router)
    setup_metrics(app)

    @app.on_event("startup")
    def _startup() -> None:
        global ranker
        logger.info("Loading naive baseline assets into memory...")
        embedding_store = NaiveEmbeddingStore.from_parquet(
            user_embeddings_path=str(settings.user_embeddings_parquet),
            item_embeddings_path=str(settings.item_embeddings_parquet),
        )
        purchase_store = NaivePurchaseHistoryStore.from_parquet(str(settings.transactions_parquet))
        ranker = NaiveDotProductRanker(embedding_store=embedding_store, purchase_history_store=purchase_store)
        logger.info(
            "Ready: users=%s items=%s interactions=%s",
            len(embedding_store.user_embeddings),
            embedding_store.item_matrix.shape[0],
            len(purchase_store.interactions_df),
        )

    return app


app = create_app()

