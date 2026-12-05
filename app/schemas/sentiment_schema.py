"""Sentiment and evidence models."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class SentimentLabel(str, Enum):
    VERY_POSITIVE = "Very Positive"
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"
    VERY_NEGATIVE = "Very Negative"
    INSUFFICIENT_EVIDENCE = "Insufficient Evidence"


class EvidenceType(str, Enum):
    DIRECT = "Direct"
    INDIRECT = "Indirect"
    HISTORICAL = "Historical"


class Reliability(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    claim: Annotated[str, Field(min_length=8, max_length=1200)]
    source_name: Annotated[str, Field(min_length=2, max_length=200)]
    source_url: HttpUrl
    published_date: date | None = None
    retrieved_date: date
    evidence_type: EvidenceType
    relevance: str = Field(pattern=r"^(High|Medium|Low)$")
    reliability: Reliability


class SentimentAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: SentimentLabel
    score: int | None = Field(ge=-2, le=2)
    confidence: float = Field(ge=0, le=1)
    summary: Annotated[str, Field(min_length=8, max_length=2000)]

    @model_validator(mode="after")
    def score_matches_label(self) -> "SentimentAssessment":
        score_by_label = {
            SentimentLabel.VERY_POSITIVE: 2,
            SentimentLabel.POSITIVE: 1,
            SentimentLabel.NEUTRAL: 0,
            SentimentLabel.NEGATIVE: -1,
            SentimentLabel.VERY_NEGATIVE: -2,
        }
        if self.label == SentimentLabel.INSUFFICIENT_EVIDENCE and self.score is not None:
            raise ValueError("Insufficient Evidence must have a null score")
        if self.label != SentimentLabel.INSUFFICIENT_EVIDENCE and score_by_label[self.label] != self.score:
            raise ValueError("Sentiment score does not match its label")
        if self.label == SentimentLabel.INSUFFICIENT_EVIDENCE and self.confidence != 0:
            raise ValueError("Insufficient Evidence must have zero confidence")
        return self
