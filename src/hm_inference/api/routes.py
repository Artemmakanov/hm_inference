from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from hm_inference.core.config import settings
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


def _get_sla_violation(timings: dict[str, float]) -> tuple[str, float, float] | None:
    thresholds = {
        "embedding_ms": settings.sla_embedding_latency_ms,
        "model_ms": settings.sla_model_latency_ms,
        "history_ms": settings.sla_history_latency_ms,
        "postprocess_ms": settings.sla_postprocess_latency_ms,
        "total_ms": settings.sla_total_latency_ms,
    }

    for stage, threshold_ms in thresholds.items():
        elapsed_ms = timings[stage]
        if elapsed_ms > threshold_ms:
            return stage, elapsed_ms, threshold_ms
    return None


@router.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(
    payload: RecommendationRequest,
    rec_ranker: NaiveDotProductRanker = Depends(get_ranker),
) -> RecommendationResponse:
    result = rec_ranker.recommend_with_timings(
        customer_id=payload.customer_id,
        top_k=payload.top_k,
        exclude_purchased=payload.exclude_purchased,
    )
    timings = {
        "embedding_ms": result.timings.embedding_ms,
        "model_ms": result.timings.model_ms,
        "history_ms": result.timings.history_ms,
        "postprocess_ms": result.timings.postprocess_ms,
        "total_ms": result.timings.total_ms,
    }
    violation = _get_sla_violation(timings)
    if violation is not None:
        stage, elapsed_ms, threshold_ms = violation
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "sla_latency_violation",
                "customer_id": payload.customer_id,
                "stage": stage,
                "elapsed_ms": round(elapsed_ms, 3),
                "threshold_ms": threshold_ms,
                "timings_ms": {name: round(value, 3) for name, value in timings.items()},
            },
        )

    return RecommendationResponse(customer_id=payload.customer_id, recommendations=result.recommendations)

