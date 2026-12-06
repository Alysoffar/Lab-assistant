"""Unit tests for PubMed E-utilities client with mocked HTTP responses."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from med_assistant.providers.cache import ResponseCache
from med_assistant.tools.pubmed_client import search_pubmed_evidence


def test_search_pubmed_evidence_parses_citations(monkeypatch, tmp_path: Path) -> None:
    esearch_resp = MagicMock()
    esearch_resp.json.return_value = {"esearchresult": {"idlist": ["12345678", "87654321"]}}
    esearch_resp.raise_for_status.return_value = None

    esummary_resp = MagicMock()
    esummary_resp.json.return_value = {
        "result": {
            "12345678": {
                "title": "Community-acquired pneumonia imaging findings.",
                "fulljournalname": "Chest",
                "pubdate": "2024 Jan",
            },
            "87654321": {
                "title": "Biomarkers CRP and WBC in respiratory infection.",
                "source": "Thorax",
                "pubdate": "2023 May",
            },
        }
    }
    esummary_resp.raise_for_status.return_value = None

    calls = [esearch_resp, esummary_resp]

    def fake_get(*_args, **_kwargs):
        return calls.pop(0)

    monkeypatch.setattr("med_assistant.tools.pubmed_client.httpx.get", fake_get)

    cache = ResponseCache(tmp_path / "cache", enabled=False)
    citations = search_pubmed_evidence(
        query="pneumonia fever",
        max_results=2,
        rate_limit_per_sec=100.0,
        cache=cache,
    )
    assert len(citations) == 2
    assert citations[0].pmid == "12345678"
    assert citations[0].url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert citations[1].year == "2023"
