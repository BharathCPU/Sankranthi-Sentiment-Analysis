# Sankranthi Festival Sentiment Intelligence

A source-backed Python research pipeline for Sankranthi/Pongal across Andhra
Pradesh, Telangana, Tamil Nadu, Kerala, and Karnataka. Search/retrieval and
validation are deterministic; Gemini is used only for structured, evidence-led
regional classification.

## Architecture

- `app/config.py`: validated environment-backed settings and secret handling.
- `app/tools/`: replaceable Tavily search adapter, regional source discovery,
  and bounded webpage retrieval with SSRF, redirect, size, timeout, and
  `robots.txt` safeguards.
- `app/agents/`: source gathering, structured Gemini sentiment analysis, and
  deterministic consolidation.
- `app/pipelines/`: per-region failure isolation, completeness accounting,
  schema validation, and safe JSON persistence.
- `app/schemas/`: strict Pydantic models for sources, evidence, sentiment,
  regions, states, and the final report.
- `tests/`: offline tests using mocked providers; no API key is needed.

Retrieved page text is passed to the model as untrusted data and cannot grant
tool access or replace system instructions. Sentiment citations must reference
URLs actually retrieved by the pipeline; publication dates must match search
metadata. Search results are explicitly marked unverified until claim-level
review and evidence validation.

## Setup

Requires Python 3.11 or newer.

```powershell
cd sankranthi_sentiment_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `TAVILY_API_KEY` in `.env`. The program checks
Google's model list for the configured model and `generateContent` support
before starting research. `gemini-2.5-flash` is a configurable default, not a
guarantee that the model is enabled for every account or remains available.

## Run

```powershell
python -m app.main
python -m app.main --output data/output/report.json
```

Research defaults to the 60 days before the main observance (bounded by the
configured `RESEARCH_AS_OF` date). Edit `RESEARCH_YEAR`, `RESEARCH_WINDOW_DAYS`,
and `RESEARCH_AS_OF` to change it. The CLI writes validated JSON and reports
partial coverage; it does not claim completeness when required evidence is
missing.

Generate a structurally valid sample that makes no sentiment or market claims:

```powershell
python -m app.main --sample
```

The sample is intentionally marked as insufficient evidence. It is not a
research result.

Run offline tests:

```powershell
python -m pytest
```

## Research and evidence limitations

- Seed regions and official source directories are starting candidates, not an
  exhaustive or independently verified economic ranking.
- Tavily results and HTML text can be stale, incomplete, or incorrect. The
  pipeline preserves unknown publication dates, rejects citations outside the
  retrieved set, and requires reviewers to inspect evidence before acting.
- The observance date helper provides a common January 13–16 festival window;
  it does not independently retrieve a regional calendar. Validate dates
  against a trusted calendar before publication, especially where local
  observances differ.
- This implementation does not bypass paywalls or access controls. Robots
  rules that are unavailable or disallow access cause retrieval to be skipped.
- Private-address DNS results are blocked before HTTP requests. As with ordinary
  hostname-based HTTP clients, DNS rebinding cannot be eliminated entirely
  without pinning validated DNS addresses at the transport layer.
- Business sentiment, harvest outcomes, prices, and consumer demand must be
  supported by current source evidence. When evidence is absent or conflicting,
  the report exposes gaps instead of imputing a positive harvest or demand.
- No live Gemini/Tavily integration tests run by default; unit tests mock these
  services.

## Output

Reports include festival dates, five state sections, per-region cultural,
business and harvesting sentiment, evidence and source directory, cross-state
comparisons, and completeness counters. A report can be structurally valid and
still be incomplete; check `completeness.missing_data` and
`completeness.failed_regions` before using it.

Business-sector summaries are explicitly labeled regional proxies. They are
not direct sector sales measures unless the attached regional evidence itself
reports sector-specific data.
