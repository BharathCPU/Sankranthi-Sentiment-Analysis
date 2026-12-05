"""Gather and screen evidence for one business region."""

from __future__ import annotations

import logging
import hashlib
from datetime import date

from ..config import Settings
from ..tools.source_discovery import SourceDiscovery
from ..tools.web_search import SearchResult
from ..tools.webpage_retriever import RetrievedPage, WebpageRetriever

logger = logging.getLogger(__name__)


class ResearchAgent:
    def __init__(
        self,
        settings: Settings,
        source_discovery: SourceDiscovery,
        retriever: WebpageRetriever,
    ) -> None:
        self._settings = settings
        self._discovery = source_discovery
        self._retriever = retriever

    def research_region(
        self, state: str, region: str, window_start: date, window_end: date
    ) -> tuple[list[dict[str, object]], list[RetrievedPage], list[str]]:
        from ..schemas.region_schema import StateName

        source_records, search_results = self._discovery.discover(StateName(state), region)
        retrieved: list[RetrievedPage] = []
        failures: list[str] = []
        seen_content: set[str] = set()
        eligible_results = [
            item for item in search_results
            if item.published_date is None or self._date_is_in_window(item, window_start, window_end)
        ]
        for result in eligible_results:
            try:
                page = self._retriever.retrieve(str(result.url))
                if page.text:
                    content_digest = hashlib.sha256(page.text.casefold().strip().encode("utf-8")).hexdigest()
                    if content_digest not in seen_content:
                        retrieved.append(page)
                        seen_content.add(content_digest)
                else:
                    failures.append(f"{result.url}: empty page content")
            except (ValueError, PermissionError, RuntimeError) as exc:
                logger.warning("Skipping source after retrieval failure (%s)", type(exc).__name__)
                failures.append(f"{result.url}: {type(exc).__name__}")
        source_lookup = {str(record.url).rstrip("/"): record for record in source_records}
        documents: list[dict[str, object]] = []
        for result in eligible_results:
            page = next((item for item in retrieved if item.url == str(result.url)), None)
            if page is None:
                continue
            source = source_lookup.get(str(result.url).rstrip("/"))
            documents.append(
                {
                    "title": result.title,
                    "url": str(result.url),
                    "published_date": result.published_date,
                    "retrieved_date": date.today().isoformat(),
                    "content": page.text[:12_000],
                    "source_name": source.source_name if source else result.title,
                    "reliability": source.reliability.value if source else "Low",
                    "source_type": source.source_type if source else "Search result",
                }
            )
        return [record.model_dump(mode="json") for record in source_records], documents, failures

    @staticmethod
    def _date_is_in_window(result: SearchResult, start: date, end: date) -> bool:
        raw_date = result.published_date
        if not raw_date:
            return True
        try:
            published = date.fromisoformat(raw_date[:10])
        except ValueError:
            return False
        return start <= published <= end
