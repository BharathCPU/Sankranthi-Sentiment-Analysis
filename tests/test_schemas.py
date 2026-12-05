from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas.final_report_schema import (
    Completeness,
    CrossStateComparison,
    FestivalInfo,
    FinalReport,
)
from app.schemas.region_schema import (
    RegionFinding,
    SentimentCategories,
    StateFinding,
    StateName,
)
from app.schemas.sentiment_schema import (
    Evidence,
    SentimentAssessment,
    SentimentLabel,
)
from app.schemas.source_schema import SourceRecord


def unknown() -> SentimentAssessment:
    return SentimentAssessment(
        label=SentimentLabel.INSUFFICIENT_EVIDENCE,
        score=None,
        confidence=0,
        summary="Current evidence is not available.",
    )


def minimal_report(states: list[StateFinding]) -> FinalReport:
    return FinalReport(
        festival=FestivalInfo(
            year=2027,
            start_date=date(2027, 1, 13),
            end_date=date(2027, 1, 16),
            research_as_of=date(2026, 12, 4),
        ),
        overall_sentiment=unknown(),
        states=states,
        source_directory=[],
        cross_state_comparison=CrossStateComparison(),
        completeness=Completeness(
            states_completed=0,
            regions_required=0,
            regions_researched=0,
            sources_discovered=0,
            sources_retrieved=0,
            evidence_records=0,
            sentiment_classifications=0,
        ),
    )


def make_state(state: StateName) -> StateFinding:
    region = RegionFinding(
        region_name="Test region",
        region_type="Commercial and agricultural",
        economic_relevance="This region is included for schema testing only.",
        business_sectors=["Retail"],
        sentiment=SentimentCategories(cultural=unknown(), business=unknown(), harvesting=unknown()),
        evidence_gap="No evidence is included in this schema fixture.",
    )
    return StateFinding(
        state=state,
        overall_sentiment=unknown(),
        regions=[region],
        state_summary="No evidence is included in this schema fixture.",
    )


def test_report_requires_all_five_states() -> None:
    with pytest.raises(ValidationError, match="all five states"):
        minimal_report([make_state(state) for state in list(StateName)[:4]])


def test_invalid_sentiment_label_and_score_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SentimentAssessment(
            label="Unknown",
            score=1,
            confidence=0.5,
            summary="Invalid label should not pass validation.",
        )
    with pytest.raises(ValidationError, match="does not match"):
        SentimentAssessment(
            label="Positive",
            score=-1,
            confidence=0.5,
            summary="Mismatched sentiment score.",
        )


def test_invalid_source_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        SourceRecord(
            source_name="Example",
            url="file:///private/data",
            source_type="Media",
            geographic_coverage=["India"],
            information_categories=["Business"],
            relevant_business_sectors=["Retail"],
            reliability="Low",
            official=False,
        )


def test_duplicate_evidence_is_rejected() -> None:
    evidence = Evidence(
        claim="Retailers reported increased festival orders.",
        source_name="Example",
        source_url="https://example.com/story",
        published_date=None,
        retrieved_date=date(2026, 12, 4),
        evidence_type="Direct",
        relevance="High",
        reliability="Medium",
    )
    payload = {
        "region_name": "Test region",
        "region_type": "Commercial",
        "economic_relevance": "This region is included for schema testing only.",
        "business_sectors": ["Retail"],
        "sentiment": {"cultural": unknown(), "business": unknown(), "harvesting": unknown()},
        "evidence": [evidence, evidence],
    }
    with pytest.raises(ValidationError, match="Duplicate evidence"):
        RegionFinding.model_validate(payload)


def test_json_serialization_round_trip() -> None:
    report = minimal_report([make_state(state) for state in StateName])
    assert FinalReport.model_validate_json(report.model_dump_json()) == report
