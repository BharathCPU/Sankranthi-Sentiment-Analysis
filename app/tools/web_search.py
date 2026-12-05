"""Explicit, replaceable web search provider using the Tavily API."""

from __future__ import annotations

import logging
import time
from typing import Protocol

import requests
from pydantic import BaseModel, ConfigDict, HttpUrl, ValidationError

from ..config import Settings

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    url: HttpUrl
    content: str = ""
    published_date: str | None = None


class SearchProvider(Protocol):
    def search(self, query: str, max_results: int) -> list[SearchResult]: ...


class TavilySearchProvider:
    """Search adapter; API credentials are only read from validated settings."""

    endpoint = "https://api.tavily.com/search"

    def __init__(self, settings: Settings) -> None:
        if settings.tavily_api_key is None:
            raise ValueError("TAVILY_API_KEY is required for web search")
        self._api_key = settings.tavily_api_key.get_secret_value()
        self._timeout = settings.request_timeout_seconds
        self._retries = settings.max_retries
        self._backoff = settings.retry_backoff_seconds

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        if not query.strip() or len(query) > 500:
            raise ValueError("Search query must contain 1-500 characters")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        payload = {
            "api_key": self._api_key,
            "query": query,
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        for attempt in range(self._retries + 1):
            try:
                response = requests.post(self.endpoint, json=payload, timeout=self._timeout)
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                body = response.json()
                return [SearchResult.model_validate(item) for item in body.get("results", [])]
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status is not None and status < 500 and status != 429:
                    logger.error("Search provider rejected request (status=%s)", status)
                    raise RuntimeError(f"Search provider returned HTTP {status}") from None
                if attempt >= self._retries:
                    logger.error("Search provider failed after retries")
                    raise RuntimeError("Search provider failed after retries") from None
            except (requests.RequestException, ValueError, ValidationError):
                if attempt >= self._retries:
                    logger.error("Search response was unavailable or invalid after retries")
                    raise RuntimeError("Search response unavailable or invalid") from None
            time.sleep(self._backoff * (2**attempt))
        raise RuntimeError("Search provider retry loop ended unexpectedly")
