"""Build, validate, and persist the consolidated research report."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

from ..agents.consolidation_agent import ConsolidationAgent
from ..config import Settings
from ..schemas.final_report_schema import (
    BusinessSectorSummary,
    Completeness,
    CrossStateComparison,
    FestivalInfo,
    FinalReport,
)
from ..schemas.region_schema import StateFinding, StateName
from ..schemas.sentiment_schema import SentimentAssessment, SentimentLabel
from ..tools.source_discovery import REGIONS
from ..utils.date_utils import festival_dates, research_window
from ..utils.paths import workspace_output_path
from .regional_research import RegionalResearchPipeline

logger = logging.getLogger(__name__)


class SentimentPipeline:
    def __init__(
        self,
        settings: Settings,
        regional_pipeline: RegionalResearchPipeline,
        consolidation_agent: ConsolidationAgent,
    ) -> None:
        self._settings = settings
        self._regional_pipeline = regional_pipeline
        self._consolidator = consolidation_agent

    def run(self, output_path: Path | None = None) -> FinalReport:
        window_start, window_end = research_window(
            self._settings.research_year,
            self._settings.research_as_of,
            self._settings.research_window_days,
        )
        start_date, end_date = festival_dates(self._settings.research_year)
        region_map, sources, counts, failed_regions = self._regional_pipeline.run(
            window_start, window_end
        )
        state_findings = [
            StateFinding(
                state=state,
                overall_sentiment=self._empty_assessment(
                    "State-level sentiment is being consolidated from regional evidence."
                ),
                regions=regions,
                state_summary="State summary pending deterministic evidence consolidation.",
            )
            for state, regions in region_map.items()
        ]
        state_findings, overall_by_category = self._consolidator.summarize_states(state_findings)
        overall = self._assessment_from_aggregate(
            overall_by_category["overall"],
            "Overall South Indian sentiment is an equal-weight regional aggregation of cultural, business, "
            "and harvesting assessments with evidence; missing categories are excluded.",
        )
        business_sector_summaries = self._consolidator.summarize_business_sectors(state_findings)
        all_regions = [region for regions in region_map.values() for region in regions]
        regions_researched = sum(1 for region in all_regions if region.evidence)
        evidence_count = sum(len(region.evidence) for regions in region_map.values() for region in regions)
        classification_count = len(all_regions) * 3
        missing_data = [
            f"{state.value}/{region.region_name}/{category}"
            for state, regions in region_map.items()
            for region in regions
            for category in ("cultural", "business", "harvesting")
            if getattr(region.sentiment, category).label == SentimentLabel.INSUFFICIENT_EVIDENCE
        ]
        sources_retrieved = counts["sources_retrieved"]
        report = FinalReport(
            festival=FestivalInfo(
                year=self._settings.research_year,
                start_date=start_date,
                end_date=end_date,
                research_as_of=self._settings.research_as_of,
            ),
            overall_sentiment=overall,
            states=state_findings,
            source_directory=sources,
            business_sector_summaries=business_sector_summaries,
            cross_state_comparison=self._cross_state_comparison(state_findings),
            completeness=Completeness(
                states_completed=sum(
                    1
                    for state in StateName
                    if region_map.get(state)
                    and all(
                        region.evidence
                        and all(
                            assessment.label != SentimentLabel.INSUFFICIENT_EVIDENCE
                            for assessment in (
                                region.sentiment.cultural,
                                region.sentiment.business,
                                region.sentiment.harvesting,
                            )
                        )
                        for region in region_map[state]
                    )
                ),
                regions_required=len(all_regions),
                regions_researched=regions_researched,
                sources_discovered=len(sources),
                sources_retrieved=sources_retrieved,
                evidence_records=evidence_count,
                sentiment_classifications=classification_count,
                missing_data=missing_data,
                failed_regions=failed_regions,
            ),
        )
        destination = output_path or self._settings.output_dir / f"report_{self._settings.research_year}.json"
        self._write_report(report, destination)
        return report

    @staticmethod
    def _empty_assessment(summary: str) -> SentimentAssessment:
        return SentimentAssessment(
            label=SentimentLabel.INSUFFICIENT_EVIDENCE,
            score=None,
            confidence=0,
            summary=summary,
        )

    @staticmethod
    def _assessment_from_aggregate(
        aggregate: tuple[str, int | None, float], summary: str
    ) -> SentimentAssessment:
        label, score, confidence = aggregate
        return SentimentAssessment(
            label=SentimentLabel(label),
            score=score,
            confidence=confidence,
            summary=summary,
        )

    @staticmethod
    def _cross_state_comparison(states: list[StateFinding]) -> CrossStateComparison:
        business = []
        harvesting = []
        cultural = []
        risks: list[str] = []
        opportunities: list[str] = []
        for state in states:
            for region in state.regions:
                prefix = f"{region.region_name} ({state.state.value})"
                if region.sentiment.business.score is not None and region.sentiment.business.score > 0:
                    business.append(prefix)
                if region.sentiment.harvesting.score is not None and region.sentiment.harvesting.score > 0:
                    harvesting.append(prefix)
                if region.sentiment.cultural.score is not None and region.sentiment.cultural.score > 0:
                    cultural.append(prefix)
                risks.extend(f"{prefix}: {item}" for item in region.risks)
                opportunities.extend(f"{prefix}: {item}" for item in region.business_opportunities)
        return CrossStateComparison(
            most_positive_business_regions=business,
            strongest_harvesting_regions=harvesting,
            highest_cultural_activity_regions=cultural,
            major_risks=risks,
            business_opportunities=opportunities,
        )

    def _write_report(self, report: FinalReport, output_path: Path) -> None:
        destination = workspace_output_path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = report.model_dump_json(indent=2)
        # Ensure serialization can be parsed before writing.
        json.loads(serialized)
        destination.write_text(serialized + "\n", encoding="utf-8")
        logger.info("Validated report written to %s", destination)


def create_insufficient_evidence_sample(as_of: date, year: int = 2027) -> FinalReport:
    """Create a schema-valid sample without making unsupported sentiment claims."""
    start_date, end_date = festival_dates(year)

    def unknown(summary: str) -> SentimentAssessment:
        return SentimentAssessment(
            label=SentimentLabel.INSUFFICIENT_EVIDENCE,
            score=None,
            confidence=0,
            summary=summary,
        )

    states: list[StateFinding] = []
    for state, candidates in REGIONS.items():
        regions = []
        for name, kind, sectors in candidates:
            regions.append(
                {
                    "region_name": name,
                    "region_type": kind,
                    "economic_relevance": (
                        f"{name} is a candidate region for research. This sample includes no verified "
                        "current economic or festival evidence."
                    ),
                    "business_sectors": sectors,
                    "sentiment": {
                        "cultural": unknown("No current evidence is included in this sample."),
                        "business": unknown("No current evidence is included in this sample."),
                        "harvesting": unknown("No current evidence is included in this sample."),
                    },
                    "business_opportunities": [],
                    "risks": [],
                    "evidence": [],
                    "evidence_gap": "Sample report only; no sources were searched or retrieved.",
                }
            )
        states.append(
            StateFinding(
                state=state,
                overall_sentiment=unknown("Sample report contains no current evidence."),
                regions=regions,
                state_summary="Sample only; no state-level sentiment is asserted.",
            )
        )
    expected = sum(len(items) for items in REGIONS.values())
    return FinalReport(
        festival=FestivalInfo(
            year=year,
            start_date=start_date,
            end_date=end_date,
            research_as_of=as_of,
        ),
        overall_sentiment=unknown("Sample report contains no current evidence."),
        states=states,
        source_directory=[],
        cross_state_comparison=CrossStateComparison(),
        completeness=Completeness(
            states_completed=0,
            regions_required=expected,
            regions_researched=0,
            sources_discovered=0,
            sources_retrieved=0,
            evidence_records=0,
            sentiment_classifications=expected * 3,
            missing_data=[
                f"{state.value}/{name}/{category}"
                for state, candidates in REGIONS.items()
                for name, _, _ in candidates
                for category in ("cultural", "business", "harvesting")
            ],
            failed_regions=[],
        ),
    )
