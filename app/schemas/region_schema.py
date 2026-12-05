"""Region and state models."""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .sentiment_schema import Evidence, SentimentAssessment


class StateName(str, Enum):
    ANDHRA_PRADESH = "Andhra Pradesh"
    TELANGANA = "Telangana"
    TAMIL_NADU = "Tamil Nadu"
    KERALA = "Kerala"
    KARNATAKA = "Karnataka"


class SentimentCategories(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cultural: SentimentAssessment
    business: SentimentAssessment
    harvesting: SentimentAssessment


class RegionFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region_name: Annotated[str, Field(min_length=2, max_length=120)]
    region_type: Annotated[str, Field(min_length=3, max_length=120)]
    economic_relevance: Annotated[str, Field(min_length=8, max_length=1200)]
    business_sectors: list[str] = Field(min_length=1, max_length=20)
    sentiment: SentimentCategories
    business_opportunities: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    evidence_gap: str | None = None

    @model_validator(mode="after")
    def require_evidence_or_gap(self) -> "RegionFinding":
        if not self.evidence and not self.evidence_gap:
            raise ValueError("A region without evidence must explain its evidence gap")
        evidence_keys = {
            (str(item.source_url).rstrip("/"), " ".join(item.claim.casefold().split()))
            for item in self.evidence
        }
        if len(evidence_keys) != len(self.evidence):
            raise ValueError("Duplicate evidence records are not allowed")
        for assessment in (
            self.sentiment.cultural,
            self.sentiment.business,
            self.sentiment.harvesting,
        ):
            if assessment.label.value == "Insufficient Evidence" and assessment.score is not None:
                raise ValueError("Insufficient evidence assessments require a null score")
        return self


class StateFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: StateName
    overall_sentiment: SentimentAssessment
    regions: list[RegionFinding] = Field(min_length=1)
    state_summary: Annotated[str, Field(min_length=8, max_length=3000)]
