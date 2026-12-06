from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup

from .article_extractor import parse_datetime_value
from .http_client import HttpFetchError, ResilientHttpClient
from .models import ReleaseItem, SourceFetchResult, canonicalize_url, title_from_slug


class SourceFetchError(RuntimeError):
    """Raised when both primary and fallback endpoints for a source fail."""


class ReleaseSource(Protocol):
    source_id: str
    provider: str

    def fetch(self, http: ResilientHttpClient) -> SourceFetchResult: ...


# --- Anthropic www.anthropic.com URL classification rules ---

_ANTHROPIC_EXCLUDED_NEWS_SLUGS = frozenset({
    "announcements",
    "policy",
    "product",
    "company",
    "research",
})

_ANTHROPIC_STATIC_ROOT_SLUGS = frozenset({
    "about",
    "accessibility",
    "api",
    "blog",
    "brand",
    "careers",
    "claude",
    "claude-corps",
    "company",
    "contact-sales",
    "cookies",
    "customers",
    "developers",
    "docs",
    "early-access",
    "economic-futures",
    "education",
    "engineering",
    "enterprise",
    "events",
    "government",
    "index",
    "jobs",
    "learn",
    "legal",
    "login",
    "media",
    "news",
    "nonprofits",
    "partners",
    "policy",
    "press",
    "pricing",
    "privacy",
    "research",
    "responsible-disclosure",
    "science",
    "security",
    "signup",
    "sitemap",
    "solutions",
    "startups",
    "status",
    "subprocessors",
    "supported-countries",
    "team",
    "terms",
    "transparency",
    "trust",
    "waitlist",
})

_ANTHROPIC_STATIC_ROOT_SUFFIXES = (
    "-addendum",
    "-agreement",
    "-disclosure",
    "-dpa",
    "-faq",
    "-guidance",
    "-hub",
    "-notice",
    "-policy",
    "-portal",
    "-rules",
    "-sla",
    "-terms",
)


def classify_anthropic_url(raw_url: str) -> tuple[bool, str, bool]:
    """Return (include, category, is_major_release) for a www.anthropic.com URL."""
    canonical = canonicalize_url(raw_url)
    if not canonical:
        return False, "", False
    parsed = urlsplit(canonical)
    if parsed.netloc != "www.anthropic.com":
        return False, "", False

    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments:
        return False, "", False

    if len(segments) == 2:
        prefix, slug = segments[0].lower(), segments[1].lower()
        if prefix == "news":
            if slug in _ANTHROPIC_EXCLUDED_NEWS_SLUGS:
                return False, "", False
            return True, "News", False
        if prefix == "research":
            return True, "Research", False
        if prefix == "claude":
            return True, "Model Release", True
        if prefix == "features":
            return True, "Feature", False
        if prefix == "institute":
            return True, "Institute", False
        if prefix == "project":
            return True, "Project", True
        if prefix == "responsible-scaling-policy":
            return True, "Policy & Safety", False
        return False, "", False

    if len(segments) == 1:
        slug = segments[0].lower()
        if slug in _ANTHROPIC_STATIC_ROOT_SLUGS:
            return False, "", False
        if any(slug.endswith(suffix) for suffix in _ANTHROPIC_STATIC_ROOT_SUFFIXES):
            return False, "", False
        is_major = (
            slug.startswith("claude-")
            or slug in ("glasswing", "system-cards", "constitution")
            or slug.startswith("threat-intelligence")
        )
        return True, ("Major Release" if is_major else "Release"), is_major

    # Depth >= 3 (e.g. /research/team/*, /legal/*, /events/*) excluded.
    return False, "", False


def _strip_xml_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _parse_sitemap_urls(xml_text: str) -> list[str]:
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        raise ValueError(f"Invalid sitemap XML: {exc}") from exc

    urls: list[str] = []
    for elem in root.iter():
        if _strip_xml_ns(elem.tag) == "loc" and elem.text and elem.text.strip():
            urls.append(elem.text.strip())
    return urls


def _parse_rss_items(xml_text: str) -> list[dict[str, object]]:
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError as exc:
        raise ValueError(f"Invalid RSS XML: {exc}") from exc

    parsed: list[dict[str, object]] = []
    for elem in root.iter():
        if _strip_xml_ns(elem.tag) != "item":
            continue
        title = ""
        link = ""
        pub_date = ""
        description = ""
        categories: list[str] = []
        for child in elem:
            name = _strip_xml_ns(child.tag)
            text = (child.text or "").strip()
            if name == "title" and text:
                title = " ".join(text.split())
            elif name == "link" and text:
                link = text
            elif name in ("pubdate", "published", "updated") and text and not pub_date:
                pub_date = text
            elif name in ("description", "summary") and text and not description:
                description = " ".join(BeautifulSoup(text, "html.parser").get_text(" ", strip=True).split())
            elif name == "category" and text:
                categories.append(" ".join(text.split()))
        if link:
            parsed.append(
                {
                    "title": title,
                    "link": link,
                    "pub_date": pub_date,
                    "description": description,
                    "categories": categories,
                }
            )
    return parsed


def _extract_anthropic_listing_links(html: str, base_url: str) -> list[ReleaseItem]:
    soup = BeautifulSoup(html, "html.parser")
    items: list[ReleaseItem] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href:
            continue
        full_url = urljoin(base_url, href)
        canonical = canonicalize_url(full_url)
        if not canonical or canonical in seen:
            continue
        include, category, is_major = classify_anthropic_url(canonical)
        if not include:
            continue
        seen.add(canonical)
        items.append(
            ReleaseItem(
                source_id="anthropic_site",
                provider="Anthropic",
                url=canonical,
                canonical_url=canonical,
                title=title_from_slug(canonical),
                category=category,
                is_major_release=is_major,
                needs_metadata_fetch=True,
            )
        )
    return items


@dataclass(slots=True)
class AnthropicSiteSource:
    sitemap_url: str = "https://www.anthropic.com/sitemap.xml"
    news_url: str = "https://www.anthropic.com/news"
    research_url: str = "https://www.anthropic.com/research"
    min_sitemap_urls: int = 50
    min_fallback_items: int = 5
    source_id: str = "anthropic_site"
    provider: str = "Anthropic"

    def fetch(self, http: ResilientHttpClient) -> SourceFetchResult:
        warnings: list[str] = []
        items_by_url: dict[str, ReleaseItem] = {}
        sitemap_ok = False

        try:
            resp = http.get(self.sitemap_url, accept="application/xml,text/xml,*/*;q=0.8")
            raw_urls = _parse_sitemap_urls(resp.text)
            if len(raw_urls) < self.min_sitemap_urls:
                raise ValueError(
                    f"Sitemap returned only {len(raw_urls)} URLs (expected >= {self.min_sitemap_urls})"
                )
            for raw_url in raw_urls:
                canonical = canonicalize_url(raw_url)
                include, category, is_major = classify_anthropic_url(canonical)
                if not include or canonical in items_by_url:
                    continue
                items_by_url[canonical] = ReleaseItem(
                    source_id=self.source_id,
                    provider=self.provider,
                    url=canonical,
                    canonical_url=canonical,
                    title=title_from_slug(canonical),
                    category=category,
                    is_major_release=is_major,
                    needs_metadata_fetch=True,
                )
            sitemap_ok = True
        except Exception as exc:
            warnings.append(f"Anthropic sitemap failed ({exc})")

        # Always merge /news and /research HTML listings so updates appear immediately
        # even if sitemap.xml caches briefly, and as automatic fallback if sitemap fails.
        html_ok_pages = 0
        for listing_url in (self.news_url, self.research_url):
            try:
                resp = http.get(listing_url)
                listing_items = _extract_anthropic_listing_links(resp.text, listing_url)
                if not listing_items:
                    raise ValueError(f"No valid links extracted from {listing_url}")
                html_ok_pages += 1
                for item in listing_items:
                    items_by_url.setdefault(item.canonical_url, item)
            except Exception as exc:
                warnings.append(f"Anthropic HTML listing {listing_url} failed ({exc})")

        if not sitemap_ok:
            if html_ok_pages < 2 or len(items_by_url) < self.min_fallback_items:
                raise SourceFetchError("; ".join(warnings) or "Anthropic discovery failed")
            return SourceFetchResult(
                source_id=self.source_id,
                provider=self.provider,
                items=list(items_by_url.values()),
                used_fallback=True,
                warnings=warnings,
            )

        if not items_by_url:
            raise SourceFetchError("Anthropic sitemap parsed 0 included release URLs")

        return SourceFetchResult(
            source_id=self.source_id,
            provider=self.provider,
            items=list(items_by_url.values()),
            used_fallback=False,
            warnings=warnings,
        )


@dataclass(slots=True)
class ClaudeArticlesSource:
    rss_url: str = "https://claude.com/resources/articles/rss.xml"
    min_items: int = 5
    source_id: str = "claude_articles"
    provider: str = "Anthropic"

    def fetch(self, http: ResilientHttpClient) -> SourceFetchResult:
        try:
            resp = http.get(self.rss_url, accept="application/rss+xml,application/xml,text/xml,*/*;q=0.8")
            raw_items = _parse_rss_items(resp.text)
        except Exception as exc:
            raise SourceFetchError(f"Claude articles RSS failed: {exc}") from exc

        items: list[ReleaseItem] = []
        seen: set[str] = set()
        for entry in raw_items:
            canonical = canonicalize_url(str(entry["link"]))
            if not canonical or canonical in seen:
                continue
            parsed = urlsplit(canonical)
            if parsed.netloc != "claude.com":
                continue
            seen.add(canonical)
            title = str(entry["title"]) or title_from_slug(canonical)
            items.append(
                ReleaseItem(
                    source_id=self.source_id,
                    provider=self.provider,
                    url=canonical,
                    canonical_url=canonical,
                    title=title,
                    category="Claude Blog",
                    published_at=parse_datetime_value(str(entry["pub_date"])),
                    excerpt=str(entry["description"]),
                    is_major_release=False,
                    needs_metadata_fetch=False,
                )
            )

        if len(items) < self.min_items:
            raise SourceFetchError(
                f"Claude articles RSS returned only {len(items)} valid items (expected >= {self.min_items})"
            )

        return SourceFetchResult(
            source_id=self.source_id,
            provider=self.provider,
            items=items,
        )


# --- OpenAI openai.com/news/rss.xml filtering rules ---

_OPENAI_EXCLUDED_CATEGORIES = frozenset({
    "ai adoption",
    "demos",
    "global affairs",
    "guides",
    "openai academy",
    "startup",
    "story",
    "webinar",
    "webinars",
})

_OPENAI_INDEX_PATH_RE = re.compile(r"^/index/[^/]+$")


def is_included_openai_item(canonical_url: str, categories: list[str]) -> bool:
    """Keep high-signal /index/<slug> announcements; drop customer stories, webinars, academy."""
    parsed = urlsplit(canonical_url)
    if parsed.netloc != "openai.com":
        return False
    if not _OPENAI_INDEX_PATH_RE.match(parsed.path):
        return False
    lowered = {cat.strip().lower() for cat in categories if cat.strip()}
    if lowered and lowered.issubset(_OPENAI_EXCLUDED_CATEGORIES):
        return False
    return True


def _extract_openai_news_html_links(html: str, base_url: str) -> list[ReleaseItem]:
    soup = BeautifulSoup(html, "html.parser")
    items: list[ReleaseItem] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if "/index/" not in href:
            continue
        full_url = urljoin(base_url, href)
        canonical = canonicalize_url(full_url)
        if not canonical or canonical in seen:
            continue
        if not is_included_openai_item(canonical, []):
            continue
        seen.add(canonical)
        items.append(
            ReleaseItem(
                source_id="openai_news",
                provider="OpenAI",
                url=canonical,
                canonical_url=canonical,
                title=title_from_slug(canonical),
                category="Announcement",
                is_major_release=False,
                needs_metadata_fetch=True,
            )
        )
    return items


@dataclass(slots=True)
class OpenAINewsSource:
    rss_url: str = "https://openai.com/news/rss.xml"
    release_sitemap_url: str = "https://openai.com/sitemap.xml/release/"
    news_html_url: str = "https://openai.com/news/"
    min_rss_items: int = 10
    min_fallback_items: int = 3
    source_id: str = "openai_news"
    provider: str = "OpenAI"

    def _fetch_release_urls(self, http: ResilientHttpClient, warnings: list[str]) -> set[str]:
        try:
            resp = http.get(self.release_sitemap_url, accept="application/xml,text/xml,*/*;q=0.8")
            urls = _parse_sitemap_urls(resp.text)
            return {canonicalize_url(u) for u in urls if u}
        except Exception as exc:
            warnings.append(f"OpenAI release-sitemap tagger unavailable ({exc})")
            return set()

    def fetch(self, http: ResilientHttpClient) -> SourceFetchResult:
        warnings: list[str] = []
        release_urls = self._fetch_release_urls(http, warnings)

        try:
            resp = http.get(self.rss_url, accept="application/rss+xml,application/xml,text/xml,*/*;q=0.8")
            raw_items = _parse_rss_items(resp.text)
            items: list[ReleaseItem] = []
            seen: set[str] = set()
            for entry in raw_items:
                canonical = canonicalize_url(str(entry["link"]))
                if not canonical or canonical in seen:
                    continue
                categories = [str(c) for c in entry["categories"]]  # type: ignore[union-attr]
                if not is_included_openai_item(canonical, categories):
                    continue
                seen.add(canonical)
                lowered_cats = {c.lower() for c in categories}
                is_major = (canonical in release_urls) or ("release" in lowered_cats)
                primary_category = "Major Release" if is_major else (categories[0] if categories else "Announcement")
                title = str(entry["title"]) or title_from_slug(canonical)
                items.append(
                    ReleaseItem(
                        source_id=self.source_id,
                        provider=self.provider,
                        url=canonical,
                        canonical_url=canonical,
                        title=title,
                        category=primary_category,
                        published_at=parse_datetime_value(str(entry["pub_date"])),
                        excerpt=str(entry["description"]),
                        is_major_release=is_major,
                        needs_metadata_fetch=False,
                    )
                )

            if len(items) < self.min_rss_items:
                raise ValueError(
                    f"OpenAI RSS returned only {len(items)} included items (expected >= {self.min_rss_items})"
                )

            return SourceFetchResult(
                source_id=self.source_id,
                provider=self.provider,
                items=items,
                used_fallback=False,
                warnings=warnings,
            )
        except Exception as rss_exc:
            warnings.append(f"OpenAI RSS failed ({rss_exc})")

        # Automatic fallback to OpenAI /news/ HTML
        try:
            resp = http.get(self.news_html_url)
            fallback_items = _extract_openai_news_html_links(resp.text, self.news_html_url)
            if len(fallback_items) < self.min_fallback_items:
                raise ValueError(
                    f"OpenAI /news/ fallback extracted only {len(fallback_items)} items "
                    f"(expected >= {self.min_fallback_items})"
                )
            for item in fallback_items:
                if item.canonical_url in release_urls:
                    item.is_major_release = True
                    item.category = "Major Release"
            return SourceFetchResult(
                source_id=self.source_id,
                provider=self.provider,
                items=fallback_items,
                used_fallback=True,
                warnings=warnings,
            )
        except Exception as html_exc:
            warnings.append(f"OpenAI /news/ HTML fallback failed ({html_exc})")
            raise SourceFetchError("; ".join(warnings)) from html_exc


def default_sources() -> list[ReleaseSource]:
    return [
        AnthropicSiteSource(),
        ClaudeArticlesSource(),
        OpenAINewsSource(),
    ]
