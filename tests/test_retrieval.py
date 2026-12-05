from datetime import date

import pytest

from app.config import Settings
from app.agents.research_agent import ResearchAgent
from app.schemas.region_schema import StateName
from app.tools.source_discovery import SourceDiscovery
from app.tools.web_search import SearchResult, TavilySearchProvider
from app.tools.webpage_retriever import WebpageRetriever
from app.utils.text_cleaner import clean_html


class EmptySearch:
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        return []


class DuplicateSearch:
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        return [
            SearchResult(title="Story", url="https://example.com/story"),
            SearchResult(title="Story copy", url="https://example.com/story"),
        ]


def test_empty_search_results_are_explicit_and_do_not_create_documents() -> None:
    settings = Settings(tavily_api_key="unused", max_search_results=3)
    discovery = SourceDiscovery(settings, EmptySearch())
    sources, results = discovery.discover(StateName.ANDHRA_PRADESH, "Guntur")
    assert sources
    assert results == []

    class NeverRetrieve:
        def retrieve(self, url: str):
            raise AssertionError("No pages should be retrieved without search results.")

    researcher = ResearchAgent(settings, discovery, NeverRetrieve())
    _, documents, failures = researcher.research_region(
        "Andhra Pradesh", "Guntur", date(2026, 10, 1), date(2026, 12, 4)
    )
    assert documents == []
    assert failures == []


def test_source_discovery_deduplicates_result_urls() -> None:
    discovery = SourceDiscovery(Settings(), DuplicateSearch())
    _, results = discovery.discover(StateName.ANDHRA_PRADESH, "Guntur")
    assert len(results) == 1


def test_html_cleaner_removes_scripts_and_caps_text() -> None:
    assert clean_html("<script>steal()</script><p>Harvest update</p>") == "Harvest update"
    assert len(clean_html("<p>" + ("x" * 100) + "</p>", max_chars=12)) == 12


def test_search_retries_transient_errors(monkeypatch) -> None:
    settings = Settings(tavily_api_key="test-key", max_retries=1, retry_backoff_seconds=0)
    provider = TavilySearchProvider(settings)
    calls = {"count": 0}

    class Response:
        status_code = 503

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests

                raise requests.HTTPError("temporary", response=self)

        def json(self):
            return {"results": [{"title": "Story", "url": "https://example.com/story"}]}

    def post(*args, **kwargs):
        calls["count"] += 1
        response = Response()
        if calls["count"] > 1:
            response.status_code = 200
        return response

    monkeypatch.setattr("app.tools.web_search.requests.post", post)
    monkeypatch.setattr("app.tools.web_search.time.sleep", lambda _: None)
    results = provider.search("Guntur festival market", 2)
    assert calls["count"] == 2
    assert results[0].title == "Story"


def test_retriever_blocks_localhost_and_private_addresses() -> None:
    retriever = WebpageRetriever(Settings())
    for url in ("http://localhost/admin", "http://127.0.0.1/", "http://192.168.1.10/"):
        with pytest.raises(ValueError):
            retriever._validate_public_url(url)


def test_retriever_rejects_non_http_schemes() -> None:
    with pytest.raises(ValueError):
        WebpageRetriever._validate_public_url("file:///C:/Windows/win.ini")
