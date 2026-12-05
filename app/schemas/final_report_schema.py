"""Final report schema and completeness validation."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .region_schema import StateFinding, StateName
from .sentiment_schema import SentimentAssessment
from .source_schema import SourceRecord


class FestivalInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "Sankranthi/Pongal"
    year: int = Field(ge=2020, le=2100)
    start_date: date
    end_date: date
    research_as_of: date

    @model_validator(mode="after")
    def valid_date_order(self) -> "FestivalInfo":
        if self.start_date > self.end_date:
            raise ValueError("Festival start_date must not be after end_date")
        return self


class CrossStateComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    most_positive_business_regions: list[str] = Field(default_factory=list)
    strongest_harvesting_regions: list[str] = Field(default_factory=list)
    highest_cultural_activity_regions: list[str] = Field(default_factory=list)
    major_risks: list[str] = Field(default_factory=list)
    business_opportunities: list[str] = Field(default_factory=list)


class BusinessSectorSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    business_sector: str = Field(min_length=2, max_length=100)
    sentiment: SentimentAssessment
    regions_considered: list[str] = Field(min_length=1)
    regions_with_evidence: list[str] = Field(default_factory=list)


class Completeness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    states_completed: int = Field(ge=0)
    states_required: int = Field(default=5, ge=5, le=5)
    regions_required: int = Field(ge=0)
    regions_researched: int = Field(ge=0)
    sources_discovered: int = Field(ge=0)
    sources_retrieved: int = Field(ge=0)
    evidence_records: int = Field(ge=0)
    sentiment_classifications: int = Field(ge=0)
    missing_data: list[str] = Field(default_factory=list)
    failed_regions: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: str = "Sankranthi Festival Sentiment Intelligence"
    festival: FestivalInfo
    overall_sentiment: SentimentAssessment
    states: list[StateFinding]
    source_directory: list[SourceRecord]
    business_sector_summaries: list[BusinessSectorSummary] = Field(default_factory=list)
    cross_state_comparison: CrossStateComparison
    completeness: Completeness

    @model_validator(mode="after")
    def include_all_states(self) -> "FinalReport":
        found = {state.state for state in self.states}
        required = set(StateName)
        if found != required or len(self.states) != len(required):
            missing = sorted(state.value for state in required - found)
            raise ValueError(f"Report must include all five states; missing: {missing}")
        return self
