"""Regional discovery seeds and search-backed source collection."""

from __future__ import annotations

from ..config import Settings
from ..schemas.region_schema import StateName
from ..schemas.source_schema import SourceRecord
from .web_search import SearchProvider, SearchResult

REGIONS: dict[StateName, list[tuple[str, str, list[str]]]] = {
    StateName.ANDHRA_PRADESH: [
        ("Vijayawada", "Commercial and transport hub", ["Retail", "Transport", "Food"]),
        ("Guntur", "Agricultural and commercial", ["Agriculture", "Retail", "Food"]),
        ("Godavari agricultural belt", "Agricultural region", ["Agriculture", "Food processing"]),
    ],
    StateName.TELANGANA: [
        ("Hyderabad", "Metropolitan commercial hub", ["Retail", "Hospitality", "Transport"]),
        ("Warangal", "Regional commercial and agricultural hub", ["Retail", "Agriculture"]),
        ("Nizamabad", "Agricultural and regional market", ["Agriculture", "Food"]),
    ],
    StateName.TAMIL_NADU: [
        ("Chennai", "Metropolitan commercial and transport hub", ["Retail", "Hospitality", "Transport"]),
        ("Coimbatore", "Industrial and textile hub", ["Textiles", "Retail", "Food"]),
        ("Thanjavur and Cauvery delta", "Agricultural region", ["Agriculture", "Food processing"]),
    ],
    StateName.KERALA: [
        ("Kochi", "Commercial and tourism hub", ["Retail", "Hospitality", "Transport"]),
        ("Thrissur", "Regional commerce and cultural hub", ["Retail", "Jewellery", "Food"]),
        ("Palakkad", "Agricultural and transport region", ["Agriculture", "Transport"]),
    ],
    StateName.KARNATAKA: [
        ("Bengaluru", "Metropolitan commercial hub", ["Retail", "Hospitality", "Transport"]),
        ("Mysuru", "Tourism and cultural hub", ["Tourism", "Retail", "Food"]),
        ("Mandya", "Agricultural region", ["Agriculture", "Food processing"]),
    ],
}

SEED_SOURCES = [
    ("AGMARKNET", "https://agmarknet.gov.in/", "Government", ["Agriculture", "Markets"], ["Agriculture", "Food"], "High", True),
    ("India Meteorological Department", "https://mausam.imd.gov.in/", "Government", ["Weather", "Agriculture"], ["Agriculture", "Transport", "Tourism"], "High", True),
    ("Press Information Bureau", "https://pib.gov.in/", "Government", ["Policy", "Business"], ["Retail", "Agriculture", "Transport"], "High", True),
    ("NABARD", "https://www.nabard.org/", "Government", ["Agriculture", "Rural economy"], ["Agriculture", "Food"], "High", True),
    ("MOSPI", "https://mospi.gov.in/", "Government", ["Economic indicators"], ["Retail", "Agriculture", "Hospitality"], "High", True),
    ("India Brand Equity Foundation", "https://www.ibef.org/", "Industry", ["Business", "Consumer markets"], ["Retail", "Textiles", "Hospitality"], "Medium", False),
]


def regions_for_state(state: StateName) -> list[dict[str, object]]:
    return [
        {"region_name": name, "region_type": kind, "business_sectors": sectors}
        for name, kind, sectors in REGIONS[state]
    ]


class SourceDiscovery:
    def __init__(self, settings: Settings, search_provider: SearchProvider) -> None:
        self._settings = settings
        self._search = search_provider

    def discover(self, state: StateName, region: str) -> tuple[list[SourceRecord], list[SearchResult]]:
        records = [
            SourceRecord(
                source_name=name,
                url=url,
                source_type=kind,
                geographic_coverage=[state.value, "India"],
                information_categories=categories,
                relevant_business_sectors=sectors,
                reliability=rating,
                official=official,
            )
            for name, url, kind, categories, sectors, rating, official in SEED_SOURCES
        ]
        query = f"{region} {state.value} Sankranthi Pongal market agriculture festival business"
        results = self._search.search(query, self._settings.max_search_results)
        known_urls = {str(record.url).rstrip("/") for record in records}
        unique_results: list[SearchResult] = []
        seen_result_urls: set[str] = set()
        for result in results:
            normalized_url = str(result.url).rstrip("/")
            if normalized_url in seen_result_urls:
                continue
            seen_result_urls.add(normalized_url)
            unique_results.append(result)
            if normalized_url in known_urls:
                continue
            records.append(
                SourceRecord(
                    source_name=f"Unverified search result: {result.title[:160]}",
                    url=result.url,
                    source_type="Search result (unverified)",
                    geographic_coverage=[region, state.value],
                    information_categories=["Requires claim-level review"],
                    relevant_business_sectors=["Requires claim-level review"],
                    reliability="Low",
                    official=False,
                )
            )
            known_urls.add(normalized_url)
        return records, unique_results
