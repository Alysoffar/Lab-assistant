"""NCBI PubMed E-utilities client with polite rate limiting, retries, and disk cache."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx

from med_assistant.domain.schemas import PubMedCitation, ToolExecutionError
from med_assistant.providers.cache import ResponseCache
from med_assistant.providers.factory import retry_with_backoff
from med_assistant.telemetry import get_logger

logger = get_logger(__name__)

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0


def _respect_rate_limit(rate_limit_per_sec: float) -> None:
    global _LAST_REQUEST_TS  # noqa: PLW0603
    min_interval = 1.0 / max(rate_limit_per_sec, 0.5)
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TS
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        _LAST_REQUEST_TS = time.monotonic()


def search_pubmed_evidence(
    query: str,
    max_results: int = 3,
    ncbi_api_key: str | None = None,
    rate_limit_per_sec: float = 3.0,
    timeout_s: float = 15.0,
    cache: ResponseCache | None = None,
) -> list[PubMedCitation]:
    """Query NCBI PubMed E-utilities (esearch + esummary) and return structured citations."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    cache_obj = cache or ResponseCache(Path("data/cache"), enabled=True)
    cache_key = {"query": cleaned_query, "max_results": max_results}
    cached = cache_obj.get("pubmed", cache_key)
    if cached is not None:
        return [PubMedCitation(**item) for item in cached]

    def _get_json(url: str, params: dict[str, str | int]) -> dict:
        def _call() -> dict:
            _respect_rate_limit(rate_limit_per_sec)
            resp = httpx.get(url, params=params, timeout=timeout_s)
            resp.raise_for_status()
            return resp.json()

        return retry_with_backoff(_call, max_retries=3)

    common_params: dict[str, str | int] = {"db": "pubmed", "retmode": "json"}
    if ncbi_api_key:
        common_params["api_key"] = ncbi_api_key

    try:
        esearch_data = _get_json(
            _ESEARCH_URL,
            {**common_params, "term": cleaned_query, "retmax": max_results, "sort": "relevance"},
        )
        pmids: list[str] = esearch_data.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return []

        esummary_data = _get_json(
            _ESUMMARY_URL,
            {**common_params, "id": ",".join(pmids)},
        )
    except httpx.HTTPError as exc:
        raise ToolExecutionError(f"PubMed E-utilities request failed: {exc}") from exc

    result_map = esummary_data.get("result", {})
    citations: list[PubMedCitation] = []

    for pmid in pmids:
        entry = result_map.get(pmid)
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title", "")).strip().rstrip(".")
        journal = str(entry.get("fulljournalname") or entry.get("source") or "").strip()
        pubdate = str(entry.get("pubdate", "")).strip()
        year = pubdate.split(" ")[0] if pubdate else ""
        if not title:
            continue
        citations.append(
            PubMedCitation(
                pmid=str(pmid),
                title=title,
                journal=journal,
                year=year,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                abstract_snippet=f"Published in {journal} ({year})." if journal else "",
                query_used=cleaned_query,
            )
        )

    cache_obj.set("pubmed", cache_key, [c.model_dump() for c in citations])
    return citations
