from datetime import date
from pathlib import Path

from app.agents.sentiment_agent import SentimentAgent
from app.agents.consolidation_agent import ConsolidationAgent
from app.config import Settings
from app.pipelines.regional_research import RegionalResearchPipeline
from app.pipelines.sentiment_pipeline import SentimentPipeline, create_insufficient_evidence_sample
from app.schemas.region_schema import SentimentCategories
from app.schemas.sentiment_schema import SentimentAssessment, SentimentLabel


class PartiallyFailingResearch:
    def __init__(self) -> None:
        self.calls = 0

    def research_region(self, state, region, window_start, window_end):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("test failure")
        return [], [], []


class NoEvidenceSentiment:
    def analyze(self, state, region_name, region_type, economic_relevance, business_sectors, documents):
        return SentimentAgent._insufficient(
            state, region_name, region_type, economic_relevance, business_sectors
        )


def test_regional_pipeline_keeps_going_after_region_failure() -> None:
    pipeline = RegionalResearchPipeline(PartiallyFailingResearch(), NoEvidenceSentiment())
    by_state, sources, counts, failed = pipeline.run(date(2026, 10, 1), date(2026, 12, 4))
    assert len(by_state) == 5
    assert sum(map(len, by_state.values())) == 15
    assert len(failed) == 15
    assert sources == []
    assert counts["sources_retrieved"] == 0


def test_sample_report_is_valid_but_explicitly_incomplete() -> None:
    report = create_insufficient_evidence_sample(date(2026, 12, 4))
    assert len(report.states) == 5
    assert report.completeness.states_completed == 0
    assert len(report.completeness.missing_data) == 45
    assert report.overall_sentiment.label.value == "Insufficient Evidence"


def test_business_sector_rollup_discloses_regional_proxy_basis() -> None:
    report = create_insufficient_evidence_sample(date(2026, 12, 4))
    state = report.states[0]
    region = state.regions[0]
    region = region.model_copy(
        update={
            "sentiment": SentimentCategories(
                cultural=region.sentiment.cultural,
                business=SentimentAssessment(
                    label=SentimentLabel.POSITIVE,
                    score=1,
                    confidence=0.7,
                    summary="A current regional business indicator was positive.",
                ),
                harvesting=region.sentiment.harvesting,
            )
        }
    )
    state = state.model_copy(update={"regions": [region, *state.regions[1:]]})
    summaries = ConsolidationAgent().summarize_business_sectors([state])
    retail = next(item for item in summaries if item["business_sector"] == "Retail")
    assert retail["sentiment"].label == SentimentLabel.POSITIVE
    assert len(retail["regions_with_evidence"]) == 1
    assert "regional proxy" in retail["sentiment"].summary


def test_sentiment_pipeline_writes_valid_json(tmp_path, monkeypatch) -> None:
    sample = create_insufficient_evidence_sample(date(2026, 12, 4))

    class ReadyRegionalPipeline:
        def run(self, window_start, window_end):
            findings = {state.state: state.regions for state in sample.states}
            return findings, [], {"sources_retrieved": 0}, []

    monkeypatch.chdir(tmp_path)
    pipeline = SentimentPipeline(
        Settings(research_year=2027, research_as_of=date(2026, 12, 4)),
        ReadyRegionalPipeline(),
        ConsolidationAgent(),
    )
    report = pipeline.run()
    output = Path("data/output/report_2027.json")
    assert output.exists()
    from app.schemas.final_report_schema import FinalReport

    parsed = FinalReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert parsed == report
    assert parsed.completeness.states_completed == 0


def test_settings_reject_path_traversal() -> None:
    try:
        Settings(output_dir="../outside")
    except ValueError:
        pass
    else:
        raise AssertionError("Unsafe output path was accepted")
