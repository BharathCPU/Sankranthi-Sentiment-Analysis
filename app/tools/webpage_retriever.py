"""Bounded webpage retrieval with SSRF and redirect protections."""

from __future__ import annotations

import ipaddress
import logging
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests

from ..config import Settings
from ..utils.text_cleaner import clean_html

logger = logging.getLogger(__name__)
REDIRECT_CODES = {301, 302, 303, 307, 308}


@dataclass(frozen=True)
class RetrievedPage:
    url: str
    text: str
    status_code: int


class WebpageRetriever:
    def __init__(self, settings: Settings, user_agent: str = "SankranthiResearchBot/1.0") -> None:
        self._timeout = settings.request_timeout_seconds
        self._max_bytes = settings.max_page_bytes
        self._user_agent = user_agent
        self._retries = settings.max_retries
        self._backoff = settings.retry_backoff_seconds
        self._robots_cache: dict[str, RobotFileParser] = {}

    @staticmethod
    def _validate_public_url(url: str) -> str:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only HTTP(S) URLs with a hostname are allowed")
        if parsed.username or parsed.password:
            raise ValueError("URLs containing credentials are not allowed")
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("URL port is invalid")
        host = parsed.hostname.rstrip(".").lower()
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
            raise ValueError("Localhost URLs are not allowed")
        try:
            addresses = {ipaddress.ip_address(host)}
        except ValueError:
            try:
                addresses = {
                    ipaddress.ip_address(item[4][0])
                    for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
                }
            except (OSError, ValueError):
                raise ValueError("URL hostname could not be resolved safely") from None
        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError("Private, reserved, and non-public network addresses are not allowed")
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))

    def _robots_allowed(self, url: str) -> bool:
        parsed = urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)
            try:
                response = requests.get(
                    self._validate_public_url(robots_url),
                    headers={"User-Agent": self._user_agent},
                    timeout=self._timeout,
                    allow_redirects=False,
                    stream=True,
                )
                try:
                    if response.status_code == 200:
                        content = bytearray()
                        for chunk in response.iter_content(chunk_size=8192):
                            content.extend(chunk)
                            if len(content) > self._max_bytes:
                                raise ValueError("robots.txt exceeded the configured size limit")
                        parser.parse(
                            content.decode(response.encoding or "utf-8", errors="replace").splitlines()
                        )
                    elif response.status_code in {404, 410}:
                        parser.parse(["User-agent: *", "Allow: /"])
                    else:
                        parser.parse(["User-agent: *", "Disallow: /"])
                finally:
                    response.close()
            except (requests.RequestException, ValueError):
                parser.parse(["User-agent: *", "Disallow: /"])
            self._robots_cache[origin] = parser
        return self._robots_cache[origin].can_fetch(self._user_agent, url)

    def retrieve(self, url: str) -> RetrievedPage:
        current_url = self._validate_public_url(url)
        if not self._robots_allowed(current_url):
            raise PermissionError("robots.txt does not allow retrieval of this URL")
        for attempt in range(self._retries + 1):
            try:
                for _ in range(6):
                    response = requests.get(
                        current_url,
                        headers={"User-Agent": self._user_agent},
                        timeout=self._timeout,
                        stream=True,
                        allow_redirects=False,
                    )
                    if response.status_code not in REDIRECT_CODES:
                        break
                    location = response.headers.get("Location")
                    response.close()
                    if not location:
                        raise ValueError("Redirect response did not include a location")
                    current_url = self._validate_public_url(urljoin(current_url, location))
                    if not self._robots_allowed(current_url):
                        raise PermissionError("robots.txt does not allow the redirect target")
                else:
                    raise ValueError("Too many redirects")
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" not in content_type and "text/plain" not in content_type:
                    response.close()
                    raise ValueError("Only HTML and plain-text pages can be retrieved")
                chunks: list[bytes] = []
                size = 0
                for chunk in response.iter_content(chunk_size=16_384):
                    size += len(chunk)
                    if size > self._max_bytes:
                        response.close()
                        raise ValueError("Webpage exceeded the configured size limit")
                    chunks.append(chunk)
                encoding = response.encoding or "utf-8"
                text = clean_html(b"".join(chunks).decode(encoding, errors="replace"))
                return RetrievedPage(url=current_url, text=text, status_code=response.status_code)
            except requests.HTTPError as exc:
                response = exc.response
                status = response.status_code if response is not None else None
                if status is None or status < 500 and status != 429:
                    logger.warning("Page retrieval failed (status=%s)", status)
                    raise RuntimeError(f"Page retrieval failed with HTTP {status}") from None
                if attempt >= self._retries:
                    logger.error("Page retrieval failed after retries")
                    raise RuntimeError("Page retrieval failed after retries") from None
            except requests.RequestException:
                if attempt >= self._retries:
                    logger.error("Page retrieval failed after retries")
                    raise RuntimeError("Page retrieval failed after retries") from None
            import time

            time.sleep(self._backoff * (2**attempt))
        raise RuntimeError("Page retrieval retry loop ended unexpectedly")
