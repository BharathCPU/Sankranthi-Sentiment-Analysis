"""Festival date and research-window helpers."""

from __future__ import annotations

from datetime import date, timedelta


def festival_dates(year: int) -> tuple[date, date]:
    """Return the common main observance dates: Bhogi through Kanuma."""
    if not 2020 <= year <= 2100:
        raise ValueError("Festival year must be between 2020 and 2100")
    return date(year, 1, 13), date(year, 1, 16)


def research_window(year: int, as_of: date, days: int = 60) -> tuple[date, date]:
    """Return the date range ending at the earlier of today and festival eve."""
    start, _ = festival_dates(year)
    end = min(as_of, start - timedelta(days=1))
    return max(date(year - 1, 1, 1), end - timedelta(days=days - 1)), end
