from __future__ import annotations

import pytest

from src.article_extractor import extract_article_content, parse_datetime_value
from src.http_client import HttpFetchError, HttpResponse, ResilientHttpClient, is_cloudflare_challenge


def test_cloudflare_challenge_detection() -> None:
    assert is_cloudflare_challenge(403, {"cf-mitigated": "challenge"}, "denied") is True
    assert is_cloudflare_challenge(403, {}, "<title>Just a moment...</title>") is True
    assert is_cloudflare_challenge(200, {}, "<html><head><title>Just a moment...</title></head></html>") is True
    assert is_cloudflare_challenge(200, {"server": "cloudflare"}, "<html><body>Normal article content</body></html>") is False


def test_resilient_http_falls_back_across_tiers() -> None:
    client = ResilientHttpClient(timeout=5, retry_delays=(0.0, 0.0), sleep_fn=lambda _: None)
    calls: list[str] = []

    def tier1(url: str, headers: dict[str, str]) -> HttpResponse:
        calls.append("tier1")
        return HttpResponse(url=url, status_code=403, text="<title>Just a moment...</title>", headers={"cf-mitigated": "challenge"}, backend="tier1")

    def tier2(url: str, headers: dict[str, str]) -> HttpResponse:
        calls.append("tier2")
        return HttpResponse(url=url, status_code=200, text="<rss>ok</rss>", headers={}, backend="tier2")

    client._strategies = lambda: [("tier1", tier1), ("tier2", tier2)]  # type: ignore[method-assign]
    resp = client.get("https://openai.com/news/rss.xml")
    assert resp.status_code == 200
    assert resp.backend == "tier2"
    assert calls == ["tier1", "tier2"]


def test_resilient_http_raises_when_all_tiers_challenged() -> None:
    client = ResilientHttpClient(timeout=5, retry_delays=(0.0,), sleep_fn=lambda _: None)

    def blocked(url: str, headers: dict[str, str]) -> HttpResponse:
        return HttpResponse(url=url, status_code=403, text="<title>Just a moment...</title>", headers={}, backend="b")

    client._strategies = lambda: [("b1", blocked), ("b2", blocked)]  # type: ignore[method-assign]
    with pytest.raises(HttpFetchError) as exc_info:
        client.get("https://openai.com/news/rss.xml")
    assert exc_info.value.is_challenge is True
    assert exc_info.value.status_code == 403


def test_article_extractor_parses_meta_jsonld_and_main_text() -> None:
    html = """<!doctype html>
    <html>
      <head>
        <title>Claude Opus 5.5 | Anthropic</title>
        <meta property="og:title" content="Introducing Claude Opus 5.5 \\ Anthropic" />
        <meta name="description" content="Our most capable frontier model for coding and reasoning." />
        <script type="application/ld+json">{"@type": "NewsArticle", "datePublished": "2026-12-04T16:30:00Z"}</script>
      </head>
      <body>
        <nav><p>Ignore navigation text that is long enough to otherwise appear.</p></nav>
        <main>
          <h1>Introducing Claude Opus 5.5</h1>
          <p>Today we are releasing Claude Opus 5.5 with substantial gains across coding and agentic workflows.</p>
          <p>Pricing remains competitive while latency drops significantly across enterprise workloads.</p>
          <script>var ignore = "This script block must never be included in extracted body";</script>
        </main>
        <footer><p>Copyright Anthropic PBC all rights reserved everywhere forever.</p></footer>
      </body>
    </html>"""
    content = extract_article_content(html)
    assert content.title == "Introducing Claude Opus 5.5"
    assert content.description == "Our most capable frontier model for coding and reasoning."
    assert content.published_at is not None
    assert content.published_at.isoformat() == "2026-12-04T16:30:00+00:00"
    assert "substantial gains across coding" in content.body
    assert "Ignore navigation" not in content.body
    assert "Copyright Anthropic" not in content.body
    assert "script block" not in content.body


def test_article_extractor_strips_related_article_cards() -> None:
    html = """<html><body><article>
      <p>This is the primary release paragraph explaining the actual product announcement in full detail.</p>
      <a href="/other"><p>This teaser paragraph inside a link card should never leak into the summary.</p></a>
      <h2>Related articles</h2>
      <p>Unrelated article text that appears after a Related articles heading must be excluded.</p>
    </article></body></html>"""
    content = extract_article_content(html)
    assert "primary release paragraph" in content.body
    assert "teaser paragraph" not in content.body
    assert "Unrelated article text" not in content.body


def test_parse_datetime_formats() -> None:
    assert parse_datetime_value("Fri, 04 Dec 2026 19:30:04 GMT") is not None
    assert parse_datetime_value("2026-12-03") is not None
    assert parse_datetime_value("Dec 4, 2026") is not None
    assert parse_datetime_value("not a date") is None
