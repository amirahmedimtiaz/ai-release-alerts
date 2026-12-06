from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from urllib.parse import urlsplit, urlunsplit


_HOST_ALIASES = {
    "anthropic.com": "www.anthropic.com",
    "www.openai.com": "openai.com",
    "www.claude.com": "claude.com",
}


def canonicalize_url(raw_url: str) -> str:
    """Normalize official Anthropic/Claude/OpenAI URLs for reliable deduplication."""
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    scheme = "https" if parts.scheme in ("http", "https", "") else parts.scheme.lower()
    host = parts.netloc.lower()
    host = _HOST_ALIASES.get(host, host)
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit((scheme, host, path, "", ""))


def title_from_slug(url: str) -> str:
    """Derive a readable fallback title from a URL path slug."""
    path = urlsplit(url).path.strip("/")
    if not path:
        return url
    slug = path.split("/")[-1]
    words = [word for word in re.split(r"[-_]+", slug) if word]
    if not words:
        return url
    acronyms = {"ai", "api", "gpt", "llm", "llms", "rl", "rsp", "sdk", "uk", "us", "eu"}
    formatted = [w.upper() if w.lower() in acronyms else w.capitalize() for w in words]
    return " ".join(formatted)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class ReleaseItem:
    source_id: str
    provider: str
    url: str
    canonical_url: str
    title: str
    category: str = "Announcement"
    published_at: datetime | None = None
    excerpt: str = ""
    is_major_release: bool = False
    needs_metadata_fetch: bool = False

    def __post_init__(self) -> None:
        if not self.canonical_url:
            self.canonical_url = canonicalize_url(self.url)


@dataclass(slots=True)
class ArticleContent:
    title: str = ""
    description: str = ""
    body: str = ""
    published_at: datetime | None = None
    fetch_error: str | None = None


@dataclass(slots=True)
class SummaryResult:
    text: str
    used_ai: bool
    model: str | None = None
    fallback_reason: str | None = None


@dataclass(slots=True)
class SourceFetchResult:
    source_id: str
    provider: str
    items: list[ReleaseItem]
    used_fallback: bool = False
    warnings: list[str] = field(default_factory=list)
