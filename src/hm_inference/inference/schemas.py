from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    customer_id: str = Field(..., description="Raw customer identifier from dataset")
    top_k: int = Field(default=10, ge=1, le=100)
    exclude_purchased: bool = Field(default=True)


class RecommendationItem(BaseModel):
    article_id: str
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    customer_id: str
    recommendations: list[RecommendationItem]

