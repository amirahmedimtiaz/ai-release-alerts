from __future__ import annotations

from dataclasses import dataclass
import pytest

from src.http_client import HttpFetchError, HttpResponse
from src.models import canonicalize_url, title_from_slug
from src.sources import (
    AnthropicSiteSource,
    ClaudeArticlesSource,
    OpenAINewsSource,
    SourceFetchError,
    classify_anthropic_url,
    is_included_openai_item,
)


@dataclass
class FakeHttp:
    responses: dict[str, str | Exception]

    def get(self, url: str, *, accept: str | None = None) -> HttpResponse:
        if url not in self.responses:
            raise HttpFetchError(f"Unmocked URL: {url}", status_code=404)
        val = self.responses[url]
        if isinstance(val, Exception):
            raise val
        return HttpResponse(url=url, status_code=200, text=val, headers={}, backend="fake")


def test_canonicalize_url_normalizes_hosts_slashes_and_queries() -> None:
    assert canonicalize_url("http://anthropic.com/news/claude-5/?utm_source=x#top") == (
        "https://www.anthropic.com/news/claude-5"
    )
    assert canonicalize_url("https://www.openai.com/index/gpt-6-astra/") == (
        "https://openai.com/index/gpt-6-astra"
    )
    assert canonicalize_url("https://www.claude.com/resources/articles/foo/") == (
        "https://claude.com/resources/articles/foo"
    )


def test_title_from_slug_handles_acronyms() -> None:
    assert title_from_slug("https://www.anthropic.com/news/claude-ai-api-update") == "Claude AI API Update"


def test_classify_anthropic_url_rules() -> None:
    assert classify_anthropic_url("https://www.anthropic.com/news/claude-opus-5-5") == (True, "News", False)
    assert classify_anthropic_url("https://www.anthropic.com/research/measuring-capabilities") == (
        True,
        "Research",
        False,
    )
    assert classify_anthropic_url("https://www.anthropic.com/claude-haiku-5-5") == (True, "Major Release", True)
    assert classify_anthropic_url("https://www.anthropic.com/glasswing") == (True, "Major Release", True)
    assert classify_anthropic_url("https://www.anthropic.com/claude/opus") == (True, "Model Release", True)
    assert classify_anthropic_url("https://www.anthropic.com/features/claude-on-mars") == (True, "Feature", False)
    assert classify_anthropic_url("https://www.anthropic.com/project/glasswing") == (True, "Project", True)

    # Excluded categories / static / depth-3 pages
    for excluded in (
        "https://www.anthropic.com/",
        "https://www.anthropic.com/news/announcements",
        "https://www.anthropic.com/news/policy",
        "https://www.anthropic.com/news/product",
        "https://www.anthropic.com/research/team/alignment",
        "https://www.anthropic.com/legal/privacy",
        "https://www.anthropic.com/events/claude-summit",
        "https://www.anthropic.com/careers",
        "https://www.anthropic.com/consumer-terms",
        "https://www.anthropic.com/privacy-policy",
        "https://www.anthropic.com/economic-futures/report",
    ):
        assert classify_anthropic_url(excluded)[0] is False, f"Expected excluded: {excluded}"


def test_anthropic_source_merges_sitemap_and_html_and_falls_back() -> None:
    sitemap_locs = "".join(
        f"<url><loc>https://www.anthropic.com/news/post-{i}</loc></url>" for i in range(55)
    )
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      {sitemap_locs}
      <url><loc>https://www.anthropic.com/claude-opus-6</loc></url>
      <url><loc>https://www.anthropic.com/legal/terms</loc></url>
    </urlset>"""
    news_html = '<a href="/news/brand-new-before-sitemap">New</a><a href="/news/announcements">Cat</a>'
    research_html = '<a href="/research/fresh-paper">Paper</a><a href="/research/team/alignment">Team</a>'

    http = FakeHttp(
        {
            "https://www.anthropic.com/sitemap.xml": sitemap_xml,
            "https://www.anthropic.com/news": news_html,
            "https://www.anthropic.com/research": research_html,
        }
    )
    result = AnthropicSiteSource().fetch(http)  # type: ignore[arg-type]
    urls = {item.canonical_url for item in result.items}
    assert result.used_fallback is False
    assert "https://www.anthropic.com/news/brand-new-before-sitemap" in urls
    assert "https://www.anthropic.com/research/fresh-paper" in urls
    assert "https://www.anthropic.com/claude-opus-6" in urls
    assert "https://www.anthropic.com/legal/terms" not in urls
    assert "https://www.anthropic.com/news/announcements" not in urls

    # Now fail sitemap -> automatic fallback to /news + /research HTML
    fallback_news = "".join(f'<a href="/news/n-{i}">N{i}</a>' for i in range(4))
    fallback_research = "".join(f'<a href="/research/r-{i}">R{i}</a>' for i in range(4))
    http_fb = FakeHttp(
        {
            "https://www.anthropic.com/sitemap.xml": HttpFetchError("503", status_code=503),
            "https://www.anthropic.com/news": fallback_news,
            "https://www.anthropic.com/research": fallback_research,
        }
    )
    fb_result = AnthropicSiteSource().fetch(http_fb)  # type: ignore[arg-type]
    assert fb_result.used_fallback is True
    assert len(fb_result.items) == 8

    # Fail both sitemap and HTML -> fail closed with SourceFetchError
    http_broken = FakeHttp(
        {
            "https://www.anthropic.com/sitemap.xml": HttpFetchError("403", status_code=403),
            "https://www.anthropic.com/news": HttpFetchError("403", status_code=403),
            "https://www.anthropic.com/research": HttpFetchError("403", status_code=403),
        }
    )
    with pytest.raises(SourceFetchError):
        AnthropicSiteSource().fetch(http_broken)  # type: ignore[arg-type]


def test_claude_articles_rss_source_parses_and_fails_closed_on_empty() -> None:
    items_xml = "".join(
        f"""<item>
          <title>Article {i}</title>
          <link>https://claude.com/resources/articles/article-{i}/</link>
          <pubDate>Thu, 03 Dec 2026 18:16:29 GMT</pubDate>
        </item>"""
        for i in range(6)
    )
    rss = f'<?xml version="1.0"?><rss version="2.0"><channel>{items_xml}</channel></rss>'
    http = FakeHttp({"https://claude.com/resources/articles/rss.xml": rss})
    res = ClaudeArticlesSource().fetch(http)  # type: ignore[arg-type]
    assert len(res.items) == 6
    assert res.items[0].canonical_url == "https://claude.com/resources/articles/article-0"
    assert res.items[0].category == "Claude Blog"
    assert res.items[0].published_at is not None

    # Too few items -> fails closed
    tiny_rss = '<?xml version="1.0"?><rss version="2.0"><channel><item><title>A</title><link>https://claude.com/resources/articles/a</link></item></channel></rss>'
    with pytest.raises(SourceFetchError):
        ClaudeArticlesSource().fetch(FakeHttp({"https://claude.com/resources/articles/rss.xml": tiny_rss}))  # type: ignore[arg-type]


def test_openai_filter_and_release_tagging_and_html_fallback() -> None:
    assert is_included_openai_item("https://openai.com/index/gpt-6-astra", ["Release"]) is True
    assert is_included_openai_item("https://openai.com/index/untagged-post", []) is True
    assert is_included_openai_item("https://openai.com/business/customer-stories/acme", []) is False
    assert is_included_openai_item("https://openai.com/index/webinar-1", ["Webinars"]) is False
    assert is_included_openai_item("https://openai.com/index/global-affairs-1", ["Global Affairs"]) is False
    assert is_included_openai_item("https://openai.com/academy/course-1", ["OpenAI Academy"]) is False

    rss_items = "".join(
        f"""<item>
          <title>Post {i}</title>
          <link>https://openai.com/index/post-{i}/</link>
          <category>Research</category>
          <description>Summary for post {i}</description>
          <pubDate>Fri, 05 Dec 2026 12:00:00 GMT</pubDate>
        </item>"""
        for i in range(11)
    )
    rss_xml = f"""<?xml version="1.0"?>
    <rss version="2.0"><channel>
      {rss_items}
      <item>
        <title>Introducing GPT-6 Astra</title>
        <link>https://openai.com/index/gpt-6-astra/</link>
        <category>Product</category>
        <description>Flagship model launch.</description>
        <pubDate>Fri, 05 Dec 2026 15:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Acme customer story</title>
        <link>https://openai.com/business/customer-stories/acme/</link>
        <description>Noise</description>
      </item>
    </channel></rss>"""
    release_sitemap = """<?xml version="1.0"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://openai.com/index/gpt-6-astra/</loc></url>
    </urlset>"""

    http = FakeHttp(
        {
            "https://openai.com/news/rss.xml": rss_xml,
            "https://openai.com/sitemap.xml/release/": release_sitemap,
        }
    )
    res = OpenAINewsSource().fetch(http)  # type: ignore[arg-type]
    assert res.used_fallback is False
    by_url = {item.canonical_url: item for item in res.items}
    assert "https://openai.com/business/customer-stories/acme" not in by_url
    astra = by_url["https://openai.com/index/gpt-6-astra"]
    assert astra.is_major_release is True
    assert astra.category == "Major Release"

    # RSS fails -> falls back to /news/ HTML
    html_fallback = "".join(f'<a href="/index/latest-{i}/">Latest {i}</a>' for i in range(4))
    http_fb = FakeHttp(
        {
            "https://openai.com/news/rss.xml": HttpFetchError("403", status_code=403),
            "https://openai.com/sitemap.xml/release/": HttpFetchError("403", status_code=403),
            "https://openai.com/news/": html_fallback,
        }
    )
    fb = OpenAINewsSource().fetch(http_fb)  # type: ignore[arg-type]
    assert fb.used_fallback is True
    assert len(fb.items) == 4
