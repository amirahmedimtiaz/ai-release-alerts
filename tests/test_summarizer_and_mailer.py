from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from src.mailer import (
    build_subject,
    deterministic_message_id,
    render_health_email,
    render_html_alert,
    render_text_alert,
)
from src.models import ArticleContent, ReleaseItem, SummaryResult
from src.summarizer import OpenAISummarizer


class _FakeResponsesAPI:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


def _sample_item(*, provider: str = "Anthropic", is_major: bool = True) -> ReleaseItem:
    return ReleaseItem(
        source_id="anthropic_site",
        provider=provider,
        url="https://www.anthropic.com/news/claude-opus-5-5",
        canonical_url="https://www.anthropic.com/news/claude-opus-5-5",
        title="Introducing <Claude> Opus 5.5",
        category="Major Release" if is_major else "News",
        published_at=datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc),
        excerpt="Official meta excerpt for Claude Opus 5.5.",
        is_major_release=is_major,
    )


def test_summarizer_succeeds_and_retries_max_output_tokens() -> None:
    attempts = {"n": 0}

    def handler(req):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return SimpleNamespace(output_text="", incomplete_details=SimpleNamespace(reason="max_output_tokens"))
        return SimpleNamespace(
            output_text=(
                "What happened: Anthropic released Claude Opus 5.5.\n"
                "Key details: Improved coding accuracy and lower latency.\n"
                "Why it matters: Raises the bar for autonomous engineering tasks."
            ),
            incomplete_details=None,
        )

    fake_client = SimpleNamespace(responses=_FakeResponsesAPI(handler))
    summarizer = OpenAISummarizer(api_key="test-key", model="gpt-5-nano", reasoning_effort="low", client=fake_client)
    article = ArticleContent(
        title="Claude Opus 5.5",
        description="Meta description.",
        body="Anthropic today announced Claude Opus 5.5 with substantial coding and reasoning improvements across API and Claude apps.",
    )
    res = summarizer.summarize(_sample_item(), article)
    assert res.used_ai is True
    assert res.model == "gpt-5-nano"
    assert "What happened:" in res.text
    assert len(fake_client.responses.calls) == 2
    assert fake_client.responses.calls[1]["max_output_tokens"] == 650 * 3


def test_summarizer_degrades_gracefully_on_api_error() -> None:
    def boom(req):
        raise RuntimeError("429 quota exceeded")

    fake_client = SimpleNamespace(responses=_FakeResponsesAPI(boom))
    summarizer = OpenAISummarizer(api_key="test-key", model="gpt-5-nano", client=fake_client)
    article = ArticleContent(
        description="Official fallback description from meta tag.",
        body="Long enough article text that triggers an OpenAI API request which then fails cleanly.",
    )
    res = summarizer.summarize(_sample_item(), article)
    assert res.used_ai is False
    assert res.text == "Official fallback description from meta tag."
    assert "429 quota exceeded" in (res.fallback_reason or "")


def test_mailer_rendering_escapes_html_and_formats_jst() -> None:
    item = _sample_item(provider="Anthropic", is_major=True)
    summary = SummaryResult(
        text=(
            "What happened: Released **Opus 5.5** <script>alert(1)</script>.\n"
            "Key details: Available on API & Claude.\n"
            "Why it matters: Faster agentic coding."
        ),
        used_ai=True,
        model="gpt-5-nano",
    )
    subject = build_subject(item)
    assert subject == "[Anthropic · Major Release] Introducing <Claude> Opus 5.5"

    html = render_html_alert(item, summary)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "MAJOR RELEASE" in html
    assert "05 Dec 2026, 00:00 JST (15:00 UTC)" in html
    assert "gpt-5-nano" in html

    text = render_text_alert(item, summary)
    assert "05 Dec 2026, 00:00 JST (15:00 UTC)" in text
    assert item.canonical_url in text

    assert deterministic_message_id(item.canonical_url) == deterministic_message_id(item.canonical_url)


def test_health_and_recovery_email_rendering() -> None:
    subj, text, html = render_health_email(
        source_id="openai_news",
        provider="OpenAI",
        consecutive_failures=3,
        error="HTTP 403 Cloudflare challenge",
        recovered=False,
    )
    assert "Health Alert" in subj
    assert "Cloudflare challenge" in text
    assert "Cloudflare challenge" in html

    r_subj, r_text, r_html = render_health_email(
        source_id="openai_news",
        provider="OpenAI",
        consecutive_failures=0,
        error="",
        recovered=True,
    )
    assert "Recovered" in r_subj
    assert "recovered" in r_text.lower()
    assert "Source Recovered" in r_html


def test_deferred_alert(monkeypatch):
    monkeypatch.setenv("DEFER_TO_CODEX", "1")
    summary = OpenAISummarizer(api_key="").summarize(_sample_item(), ArticleContent())
    assert not summary.used_ai
    for render in (render_html_alert, render_text_alert):
        content = render(_sample_item(), summary)
        assert "Codex summary pending." in content
        assert "API_KEY" not in content
