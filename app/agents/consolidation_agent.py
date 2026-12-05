"""Evidence-aware deterministic consolidation."""

from __future__ import annotations

from ..schemas.region_schema import StateFinding
from ..schemas.sentiment_schema import SentimentAssessment, SentimentLabel


class ConsolidationAgent:
    @staticmethod
    def _aggregate(findings: list[StateFinding], category: str) -> tuple[str, int | None, float]:
        assessed = [
            getattr(region.sentiment, category)
            for state in findings
            for region in state.regions
            if getattr(region.sentiment, category).score is not None
        ]
        return ConsolidationAgent._aggregate_assessments(assessed)

    @staticmethod
    def _aggregate_assessments(assessed: list[SentimentAssessment]) -> tuple[str, int | None, float]:
        if not assessed:
            return "Insufficient Evidence", None, 0
        score = round(sum(item.score or 0 for item in assessed) / len(assessed))
        label = {
            2: "Very Positive",
            1: "Positive",
            0: "Neutral",
            -1: "Negative",
            -2: "Very Negative",
        }[score]
        confidence = sum(item.confidence for item in assessed) / len(assessed)
        return label, score, round(confidence, 2)

    def summarize_states(self, states: list[StateFinding]) -> tuple[list[StateFinding], dict[str, object]]:
        summaries: list[StateFinding] = []
        for state in states:
            sentiment_label, sentiment_score, confidence = self._aggregate([state], "business")
            evidence_regions = sum(
                1 for region in state.regions if region.sentiment.business.score is not None
            )
            summary = (
                f"Business findings: {sentiment_label} (score {sentiment_score}) across "
                f"{evidence_regions} of {len(state.regions)} regions with sufficient evidence. "
                "Interpretations reflect only the evidence records attached to those regions."
            )
            summaries.append(
                StateFinding(
                    state=state.state,
                    overall_sentiment=SentimentAssessment(
                        label=SentimentLabel(sentiment_label),
                        score=sentiment_score,
                        confidence=confidence,
                        summary=summary,
                    ),
                    regions=state.regions,
                    state_summary=summary,
                )
            )
        overall = {}
        for category in ("cultural", "business", "harvesting"):
            overall[category] = self._aggregate(summaries, category)
        overall_assessments = [
            getattr(region.sentiment, category)
            for state in summaries
            for region in state.regions
            for category in ("cultural", "business", "harvesting")
            if getattr(region.sentiment, category).score is not None
        ]
        overall["overall"] = self._aggregate_assessments(overall_assessments)
        return summaries, overall

    def summarize_business_sectors(self, states: list[StateFinding]) -> list[dict[str, object]]:
        sector_regions: dict[str, list[tuple[str, SentimentAssessment]]] = {}
        for state in states:
            for region in state.regions:
                region_key = f"{region.region_name} ({state.state.value})"
                for sector in region.business_sectors:
                    sector_regions.setdefault(sector, []).append(
                        (region_key, region.sentiment.business)
                    )
        summaries = []
        for sector, entries in sorted(sector_regions.items()):
            considered = [name for name, _ in entries]
            with_evidence = [
                (name, assessment)
                for name, assessment in entries
                if assessment.score is not None
            ]
            label, score, confidence = self._aggregate_assessments(
                [assessment for _, assessment in with_evidence]
            )
            summary = (
                f"Regional business sentiment indicates {label} (score {score}) in "
                f"{len(with_evidence)} of {len(entries)} regions where evidence was sufficient. "
                "This is a regional proxy, not a sector-specific sales measure."
            )
            summaries.append(
                {
                    "business_sector": sector,
                    "sentiment": SentimentAssessment(
                        label=SentimentLabel(label),
                        score=score,
                        confidence=confidence,
                        summary=summary,
                    ),
                    "regions_considered": considered,
                    "regions_with_evidence": [name for name, _ in with_evidence],
                }
            )
        return summaries
