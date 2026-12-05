"""Research all required regions while containing per-region failures."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from ..agents.research_agent import ResearchAgent
from ..agents.sentiment_agent import SentimentAgent
from ..schemas.region_schema import RegionFinding, SentimentCategories, StateName
from ..schemas.sentiment_schema import SentimentAssessment, SentimentLabel
from ..tools.source_discovery import regions_for_state

logger = logging.getLogger(__name__)


class RegionalResearchPipeline:
    def __init__(
        self,
        research_agent: ResearchAgent,
        sentiment_agent: SentimentAgent,
    ) -> None:
        self._research_agent = research_agent
        self._sentiment_agent = sentiment_agent

    def run(
        self, window_start: date, window_end: date
    ) -> tuple[dict[StateName, list[RegionFinding]], list[dict[str, Any]], dict[str, int], list[str]]:
        findings_by_state: dict[StateName, list[RegionFinding]] = {}
        source_records: dict[str, dict[str, Any]] = {}
        retrieved_urls: set[str] = set()
        failed_regions: list[str] = []
        for state in StateName:
            findings_by_state[state] = []
            for candidate in regions_for_state(state):
                name = str(candidate["region_name"])
                try:
                    sources, documents, retrieval_failures = self._research_agent.research_region(
                        state.value, name, window_start, window_end
                    )
                    for source in sources:
                        source_records.setdefault(str(source["url"]).rstrip("/"), source)
                    retrieved_urls.update(str(item["url"]).rstrip("/") for item in documents)
                    finding = self._sentiment_agent.analyze(
                        state=state.value,
                        region_name=name,
                        region_type=str(candidate["region_type"]),
                        economic_relevance=(
                            f"{name} is a {candidate['region_type'].lower()} with relevance "
                            f"to sectors {', '.join(candidate['business_sectors'])}."
                        ),
                        business_sectors=list(candidate["business_sectors"]),
                        documents=documents,
                    )
                    findings_by_state[state].append(finding)
                    if not documents:
                        failed_regions.append(f"{state.value}/{name}")
                    if retrieval_failures:
                        logger.info(
                            "Region had retrieval gaps (state=%s, region=%s, failures=%d)",
                            state.value,
                            name,
                            len(retrieval_failures),
                        )
                except Exception as exc:
                    logger.error(
                        "Region research failed (state=%s, region=%s, error=%s)",
                        state.value,
                        name,
                        type(exc).__name__,
                    )
                    failed_regions.append(f"{state.value}/{name}")
                    findings_by_state[state].append(
                        self._insufficient_finding(state, candidate, type(exc).__name__)
                    )
        counts = {"sources_retrieved": len(retrieved_urls)}
        return findings_by_state, list(source_records.values()), counts, failed_regions

    @staticmethod
    def _insufficient_finding(
        state: StateName, candidate: dict[str, object], reason: str
    ) -> RegionFinding:
        def assessment() -> SentimentAssessment:
            return SentimentAssessment(
                label=SentimentLabel.INSUFFICIENT_EVIDENCE,
                score=None,
                confidence=0,
                summary="Classification was not possible because current source evidence was unavailable.",
            )

        name = str(candidate["region_name"])
        return RegionFinding(
            region_name=name,
            region_type=str(candidate["region_type"]),
            economic_relevance=(
                f"{name} is a regional business candidate; the economic profile has not been validated "
                "by retrieved current sources."
            ),
            business_sectors=list(candidate["business_sectors"]),
            sentiment=SentimentCategories(
                cultural=assessment(),
                business=assessment(),
                harvesting=assessment(),
            ),
            evidence_gap=f"Research failed for {state.value}/{name} ({reason}); no classification asserted.",
        )
