from __future__ import annotations

from fastapi import APIRouter, Depends

from hm_inference.inference.ranker import NaiveDotProductRanker
from hm_inference.inference.schemas import RecommendationRequest, RecommendationResponse

router = APIRouter()


def get_ranker() -> NaiveDotProductRanker:
    from hm_inference.app import ranker

    if ranker is None:
        raise RuntimeError("Ranker is not initialized.")
    return ranker


@router.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(
    payload: RecommendationRequest,
    rec_ranker: NaiveDotProductRanker = Depends(get_ranker),
) -> RecommendationResponse:
    recommendations = rec_ranker.recommend(
        customer_id=payload.customer_id,
        top_k=payload.top_k,
        exclude_purchased=payload.exclude_purchased,
    )
    return RecommendationResponse(customer_id=payload.customer_id, recommendations=recommendations)

