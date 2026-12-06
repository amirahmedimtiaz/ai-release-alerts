from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import re
from typing import Any

from bs4 import BeautifulSoup

from .models import ArticleContent

_TITLE_SUFFIX_RE = re.compile(
    r"\s*(?:[|\\·—–-]\s*(?:Anthropic|OpenAI|Claude))\s*$",
    flags=re.IGNORECASE,
)

_HUMAN_DATE_FORMATS = (
    "%B %d, %Y",
    "%b %d, %Y",
    "%Y-%m-%d",
    "%d %B %Y",
    "%d %b %Y",
)

_NOISE_TAGS = ("script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe")

_STOP_SECTION_HEADINGS = frozenset({
    "related articles",
    "related posts",
    "related content",
    "keep reading",
    "more from anthropic",
    "more from openai",
    "more from claude",
    "continue reading",
})


def parse_datetime_value(raw: str | None) -> datetime | None:
    """Parse ISO-8601, RFC 2822, or common human date strings into UTC datetime."""
    if not raw:
        return None
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return None

    # 1. ISO-8601 (with optional trailing Z)
    iso_candidate = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    # 2. RFC 2822 (RSS pubDate)
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass

    # 3. Human formats (e.g. "Dec 4, 2026" or "December 4, 2026")
    for fmt in _HUMAN_DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    # 4. Embedded ISO date prefix (e.g. "2026-12-04T...")
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", cleaned)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


def _clean_title(raw: str) -> str:
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        return ""
    stripped = _TITLE_SUFFIX_RE.sub("", cleaned).strip()
    return stripped or cleaned


def _meta_content(soup: BeautifulSoup, *, prop: str | None = None, name: str | None = None) -> str:
    attrs: dict[str, str] = {}
    if prop:
        attrs["property"] = prop
    if name:
        attrs["name"] = name
    tag = soup.find("meta", attrs=attrs)
    if tag and tag.get("content"):
        return " ".join(str(tag["content"]).split()).strip()
    return ""


def _extract_jsonld_date(soup: BeautifulSoup) -> datetime | None:
    def _walk(node: Any) -> datetime | None:
        if isinstance(node, list):
            for item in node:
                found = _walk(item)
                if found:
                    return found
            return None
        if isinstance(node, dict):
            for key in ("datePublished", "dateCreated", "uploadDate"):
                val = node.get(key)
                if isinstance(val, str):
                    parsed = parse_datetime_value(val)
                    if parsed:
                        return parsed
            graph = node.get("@graph")
            if graph is not None:
                return _walk(graph)
        return None

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        found = _walk(payload)
        if found:
            return found
    return None


def extract_article_content(html: str, *, max_body_chars: int = 20_000) -> ArticleContent:
    """Extract clean title, description, publish date, and body text from SSR HTML."""
    soup = BeautifulSoup(html, "html.parser")

    raw_title = (
        _meta_content(soup, prop="og:title")
        or _meta_content(soup, name="twitter:title")
        or (soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "")
        or (soup.title.get_text(" ", strip=True) if soup.title else "")
    )
    title = _clean_title(raw_title)

    description = (
        _meta_content(soup, name="description")
        or _meta_content(soup, prop="og:description")
        or _meta_content(soup, name="twitter:description")
    )

    published_at = (
        parse_datetime_value(_meta_content(soup, prop="article:published_time"))
        or _extract_jsonld_date(soup)
    )
    if published_at is None:
        time_tag = soup.find("time")
        if time_tag:
            published_at = parse_datetime_value(time_tag.get("datetime") or time_tag.get_text(" ", strip=True))

    # Extract clean main text without mutating metadata already captured.
    article_tag = soup.find("article")
    if article_tag and len(article_tag.get_text(" ", strip=True)) >= 200:
        container = article_tag
    else:
        container = soup.find("main") or article_tag or soup.body or soup
    for tag in container.find_all(_NOISE_TAGS):
        tag.decompose()

    blocks: list[str] = []
    seen_blocks: set[str] = set()
    for elem in container.find_all(["h1", "h2", "h3", "p", "li", "blockquote"]):
        if elem.find_parent("a") is not None:
            continue
        text = " ".join(elem.get_text(" ", strip=True).split()).strip()
        if elem.name in ("h2", "h3") and text.lower() in _STOP_SECTION_HEADINGS:
            break
        if len(text) < 25:
            continue
        if text in seen_blocks:
            continue
        seen_blocks.add(text)
        blocks.append(text)

    body = "\n\n".join(blocks)
    if len(body) > max_body_chars:
        body = body[:max_body_chars].rsplit(" ", 1)[0].strip()

    return ArticleContent(
        title=title,
        description=description,
        body=body,
        published_at=published_at,
    )
