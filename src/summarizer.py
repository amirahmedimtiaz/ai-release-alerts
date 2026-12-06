from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .models import ArticleContent, ReleaseItem, SummaryResult


def _build_fallback_summary(item: ReleaseItem, article: ArticleContent, reason: str) -> SummaryResult:
    """Always produce a clean, honest fallback summary so no alert is ever dropped."""
    excerpt = (article.description or item.excerpt).strip()
    if excerpt:
        text = excerpt
    elif article.body.strip():
        paragraphs = [p.strip() for p in article.body.split("\n\n") if p.strip()]
        snippet = " ".join(paragraphs[:2])
        if len(snippet) > 480:
            snippet = snippet[:480].rsplit(" ", 1)[0].strip() + "..."
        text = snippet
    else:
        text = "Article text could not be fetched automatically. Open the official release link below for full details."
    return SummaryResult(text=text, used_ai=False, model=None, fallback_reason=reason)


@dataclass(slots=True)
class OpenAISummarizer:
    api_key: str
    model: str = "gpt-5-nano"
    reasoning_effort: str = "low"
    max_input_chars: int = 16_000
    max_output_tokens: int = 650
    client: object | None = None

    def __post_init__(self) -> None:
        if self.client is None and self.api_key:
            try:
                from openai import OpenAI
            except ImportError:  # pragma: no cover
                self.client = None
                return
            self.client = OpenAI(api_key=self.api_key, timeout=30.0, max_retries=2)

    def summarize(self, item: ReleaseItem, article: ArticleContent) -> SummaryResult:
        source_text = (article.body or article.description or item.excerpt).strip()
        source_text = source_text[: self.max_input_chars]

        if not self.api_key:
            return _build_fallback_summary(item, article, "OPENAI_API_KEY not configured")
        if self.client is None:
            return _build_fallback_summary(item, article, "openai package not installed")
        if len(source_text) < 40:
            return _build_fallback_summary(item, article, "Insufficient article text for AI summary")

        published = (
            article.published_at.isoformat()
            if article.published_at
            else (item.published_at.isoformat() if item.published_at else "unknown")
        )
        prompt = f"""Summarize the following official {item.provider} release/announcement for a busy reader tracking frontier AI labs.

Requirements:
- Use only facts present in the supplied text; never invent benchmarks, dates, pricing, or model names.
- Return exactly three concise plain-text lines in this format:
  What happened: <1-2 clear sentences stating what was announced or released>
  Key details: <concrete models, capabilities, pricing, availability, or results mentioned>
  Why it matters: <1 concise sentence on practical or industry significance>
- Do not use Markdown, bullet points, asterisks, or bold markers.
- Keep the entire response under 150 words.

Source: {item.provider} ({item.category})
Title: {item.title}
Published: {published}

Content:
{source_text}
"""

        request: dict[str, object] = {
            "model": self.model,
            "instructions": "You are a concise, accurate AI-industry editor summarizing official lab releases.",
            "input": prompt,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            "safety_identifier": hashlib.sha256(item.canonical_url.encode("utf-8")).hexdigest()[:32],
        }
        if self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}

        try:
            response = self._call_responses(request)
            result_text = str(getattr(response, "output_text", "") or "").strip()
            details = getattr(response, "incomplete_details", None)
            if not result_text and getattr(details, "reason", None) == "max_output_tokens":
                retry_req = dict(request)
                retry_req["max_output_tokens"] = self.max_output_tokens * 3
                response = self._call_responses(retry_req)
                result_text = str(getattr(response, "output_text", "") or "").strip()
        except Exception as exc:
            return _build_fallback_summary(item, article, f"OpenAI API error: {exc}")

        if not result_text:
            return _build_fallback_summary(item, article, "OpenAI returned empty output")

        return SummaryResult(text=result_text, used_ai=True, model=self.model)

    def _call_responses(self, request: dict[str, object]) -> object:
        assert self.client is not None
        try:
            return self.client.responses.create(**request)  # type: ignore[attr-defined]
        except Exception as exc:
            # If a configured model rejects the `reasoning` parameter, retry once without it.
            if "reasoning" in request and "reasoning" in str(exc).lower():
                fallback_req = {k: v for k, v in request.items() if k != "reasoning"}
                return self.client.responses.create(**fallback_req)  # type: ignore[attr-defined]
            raise
