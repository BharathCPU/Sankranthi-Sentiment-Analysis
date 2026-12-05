"""Source directory metadata."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from .sentiment_schema import Reliability


class SourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_name: str = Field(min_length=2, max_length=200)
    url: HttpUrl
    source_type: str = Field(min_length=2, max_length=80)
    geographic_coverage: list[str] = Field(min_length=1)
    information_categories: list[str] = Field(min_length=1)
    relevant_business_sectors: list[str] = Field(min_length=1)
    reliability: Reliability
    official: bool
