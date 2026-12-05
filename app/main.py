"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .agents.consolidation_agent import ConsolidationAgent
from .agents.research_agent import ResearchAgent
from .agents.sentiment_agent import SentimentAgent, verify_gemini_model
from .config import get_settings
from .pipelines.regional_research import RegionalResearchPipeline
from .pipelines.sentiment_pipeline import SentimentPipeline, create_insufficient_evidence_sample
from .tools.source_discovery import SourceDiscovery
from .tools.web_search import TavilySearchProvider
from .tools.webpage_retriever import WebpageRetriever
from .utils.logging_config import configure_logging
from .utils.paths import workspace_output_path

logger = logging.getLogger(__name__)


def build_pipeline() -> SentimentPipeline:
    settings = get_settings()
    verify_gemini_model(settings)
    search_provider = TavilySearchProvider(settings)
    retriever = WebpageRetriever(settings)
    source_discovery = SourceDiscovery(settings, search_provider)
    research_agent = ResearchAgent(settings, source_discovery, retriever)
    sentiment_agent = SentimentAgent(settings)
    regional_pipeline = RegionalResearchPipeline(research_agent, sentiment_agent)
    return SentimentPipeline(settings, regional_pipeline, ConsolidationAgent())


def main() -> None:
    parser = argparse.ArgumentParser(description="Research South Indian Sankranthi/Pongal sentiment.")
    parser.add_argument("--sample", action="store_true", help="Write a schema-valid no-evidence sample report.")
    parser.add_argument("--output", type=Path, help="Workspace-relative JSON output path.")
    args = parser.parse_args()
    configure_logging()
    settings = get_settings()
    if args.sample:
        destination = args.output or settings.output_dir / "sample_report.json"
        destination = workspace_output_path(destination)
        sample = create_insufficient_evidence_sample(settings.research_as_of, settings.research_year)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(sample.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"Sample report written to {destination}")
        return
    if settings.tavily_api_key is None or settings.gemini_api_key is None:
        parser.error("Set TAVILY_API_KEY and GEMINI_API_KEY in .env before running research.")
    report = build_pipeline().run(args.output)
    print(
        f"Report complete: {report.completeness.states_completed}/"
        f"{report.completeness.states_required} states, "
        f"{report.completeness.evidence_records} evidence records."
    )


if __name__ == "__main__":
    main()
