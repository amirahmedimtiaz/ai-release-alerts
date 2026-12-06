from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable

from .article_extractor import extract_article_content, parse_datetime_value
from .config import Settings
from .http_client import ResilientHttpClient
from .mailer import GmailMailer, build_subject
from .models import ArticleContent, ReleaseItem, utc_now
from .sources import ReleaseSource
from .state import AlertState
from .summarizer import OpenAISummarizer


@dataclass(slots=True)
class CycleStats:
    sources_ok: int = 0
    sources_failed: int = 0
    baselined_items: int = 0
    discovered_new: int = 0
    sent_alerts: int = 0
    stale_skipped: int = 0
    deferred_retries: int = 0
    expired_retries: int = 0
    health_alerts_sent: int = 0
    recovery_alerts_sent: int = 0
    errors: list[str] = field(default_factory=list)


def _cooldown_elapsed(last_alerted_iso: str | None, *, now: datetime, cooldown_hours: int) -> bool:
    if not last_alerted_iso:
        return True
    parsed = parse_datetime_value(last_alerted_iso)
    if parsed is None:
        return True
    return (now.astimezone(timezone.utc) - parsed) >= timedelta(hours=cooldown_hours)


def _retry_expired(entry: dict | None, *, now: datetime, max_retry_age_hours: int) -> bool:
    if not entry:
        return False
    first_seen = parse_datetime_value(entry.get("first_seen_at"))
    if first_seen is None:
        return False
    return (now.astimezone(timezone.utc) - first_seen) >= timedelta(hours=max_retry_age_hours)


def _fetch_article(http: ResilientHttpClient, item: ReleaseItem) -> ArticleContent:
    try:
        resp = http.get(item.url)
        return extract_article_content(resp.text)
    except Exception as exc:
        return ArticleContent(fetch_error=str(exc))


def _sort_key_newest_first(item: ReleaseItem, now: datetime) -> tuple[float, str]:
    ts = item.published_at.astimezone(timezone.utc).timestamp() if item.published_at else now.timestamp()
    return (-ts, item.canonical_url)


def run_cycle(
    *,
    settings: Settings,
    state: AlertState,
    sources: Iterable[ReleaseSource],
    http: ResilientHttpClient,
    summarizer: OpenAISummarizer,
    mailer: GmailMailer | None,
    now: datetime | None = None,
    preview_summarize_limit: int = 0,
) -> CycleStats:
    now_utc = (now or utc_now()).astimezone(timezone.utc)
    state.touch_heartbeat(now_utc)
    state.prune_deliveries(now_utc)
    stats = CycleStats()

    new_candidates: list[ReleaseItem] = []
    preview_candidates: list[ReleaseItem] = []

    for source in sources:
        health = state.get_source_health(source.source_id, source.provider)
        try:
            result = source.fetch(http)
        except Exception as exc:
            stats.sources_failed += 1
            err_text = str(exc)
            stats.errors.append(f"{source.source_id}: {err_text}")
            health["consecutive_failures"] = int(health.get("consecutive_failures", 0)) + 1
            health["last_error"] = err_text[:500]
            print(
                f"[{source.source_id}] FETCH FAILED "
                f"(consecutive={health['consecutive_failures']}): {err_text}",
                flush=True,
            )

            if (
                health["consecutive_failures"] >= settings.health_alert_threshold
                and _cooldown_elapsed(
                    health.get("last_alerted_at"),
                    now=now_utc,
                    cooldown_hours=settings.health_alert_cooldown_hours,
                )
            ):
                if settings.dry_run or mailer is None:
                    print(f"[{source.source_id}] [dry-run] Would send health alert", flush=True)
                else:
                    try:
                        mailer.send_health_alert(
                            source_id=source.source_id,
                            provider=source.provider,
                            consecutive_failures=health["consecutive_failures"],
                            error=err_text,
                            now=now_utc,
                        )
                        health["last_alerted_at"] = now_utc.isoformat()
                        health["alert_active"] = True
                        stats.health_alerts_sent += 1
                        print(f"[{source.source_id}] Health alert email sent", flush=True)
                    except Exception as mail_exc:
                        stats.errors.append(f"{source.source_id} health-alert mail failed: {mail_exc}")
                        print(f"[{source.source_id}] Health alert mail failed: {mail_exc}", flush=True)
            continue

        # Source succeeded!
        stats.sources_ok += 1
        was_alert_active = bool(health.get("alert_active"))
        had_failures = int(health.get("consecutive_failures", 0)) > 0
        health["consecutive_failures"] = 0
        health["last_error"] = ""
        # Store exact timestamp on first check/recovery, and hourly buckets while idle
        # so quiet 3-minute cycles do not create 480 Git commits/day on alert-state.
        if had_failures or not health.get("last_ok_at"):
            health["last_ok_at"] = now_utc.isoformat()
        else:
            health["last_ok_at"] = now_utc.strftime("%Y-%m-%dT%H:00:00+00:00")

        for warning in result.warnings:
            print(f"[{source.source_id}] warning: {warning}", flush=True)

        if was_alert_active:
            if settings.dry_run or mailer is None:
                print(f"[{source.source_id}] [dry-run] Would send recovery email", flush=True)
            else:
                try:
                    mailer.send_health_recovery(
                        source_id=source.source_id,
                        provider=source.provider,
                        now=now_utc,
                    )
                    health["alert_active"] = False
                    stats.recovery_alerts_sent += 1
                    print(f"[{source.source_id}] Recovery email sent", flush=True)
                except Exception as mail_exc:
                    stats.errors.append(f"{source.source_id} recovery mail failed: {mail_exc}")
                    print(f"[{source.source_id}] Recovery mail failed: {mail_exc}", flush=True)

        if preview_summarize_limit > 0 and result.items:
            preview_candidates.append(result.items[0])

        # First-run per-source baselining: record all existing items without flooding inbox.
        if not state.is_source_initialized(source.source_id):
            added = 0
            for item in result.items:
                if not state.is_seen(item.canonical_url):
                    if not settings.dry_run:
                        state.mark_seen(item, status="baseline", now=now_utc)
                    added += 1
            if not settings.dry_run:
                state.mark_source_initialized(source.source_id, now_utc)
            stats.baselined_items += added
            fallback_note = " (fallback)" if result.used_fallback else ""
            print(
                f"[{source.source_id}] Baselined {added} existing URLs{fallback_note} "
                f"(total discovered={len(result.items)})",
                flush=True,
            )
            continue

        unseen = [item for item in result.items if not state.is_seen(item.canonical_url)]
        fallback_note = " (fallback)" if result.used_fallback else ""
        print(
            f"[{source.source_id}] OK{fallback_note}: total={len(result.items)}, new={len(unseen)}",
            flush=True,
        )
        new_candidates.extend(unseen)

    # Deduplicate candidates across sources by canonical_url.
    unique_candidates: dict[str, ReleaseItem] = {}
    for item in new_candidates:
        unique_candidates.setdefault(item.canonical_url, item)

    ordered = sorted(unique_candidates.values(), key=lambda item: _sort_key_newest_first(item, now_utc))
    stats.discovered_new = len(ordered)

    sent_this_cycle = 0
    for item in ordered:
        retry_info = state.retry_entry(item.canonical_url)
        if _retry_expired(retry_info, now=now_utc, max_retry_age_hours=settings.max_retry_age_hours):
            if not settings.dry_run:
                state.mark_seen(item, status="expired", now=now_utc)
            stats.expired_retries += 1
            print(f"[{item.source_id}] Retry window expired for {item.canonical_url}", flush=True)
            continue

        if sent_this_cycle >= settings.max_emails_per_cycle:
            print(
                f"[{item.source_id}] Cycle email cap ({settings.max_emails_per_cycle}) reached; "
                f"deferring {item.canonical_url} to next cycle",
                flush=True,
            )
            break

        if state.sent_last_24h(now_utc) >= settings.max_emails_per_day:
            print(
                f"[{item.source_id}] 24h email cap ({settings.max_emails_per_day}) reached; "
                f"deferring {item.canonical_url}",
                flush=True,
            )
            break

        # Enrich item by fetching the official article HTML.
        article = _fetch_article(http, item)
        if article.fetch_error:
            prior_attempts = int((retry_info or {}).get("attempts", 0))
            if item.needs_metadata_fetch and prior_attempts < 1:
                # For sitemap/HTML discoveries where we don't have a real title yet,
                # defer 1 cycle (3 min) so newly published pages can finish propagating.
                if not settings.dry_run:
                    state.record_retry(item.canonical_url, error=article.fetch_error, now=now_utc)
                stats.deferred_retries += 1
                print(
                    f"[{item.source_id}] Deferring 1 cycle for metadata fetch on "
                    f"{item.canonical_url}: {article.fetch_error}",
                    flush=True,
                )
                continue
            print(
                f"[{item.source_id}] Article HTML unavailable for {item.canonical_url} "
                f"({article.fetch_error}); proceeding with fallback metadata",
                flush=True,
            )
        else:
            if article.title and (item.needs_metadata_fetch or not item.title):
                item.title = article.title
            if article.published_at and item.published_at is None:
                item.published_at = article.published_at
            if article.description and not item.excerpt:
                item.excerpt = article.description

        # Protect against old CMS backfills suddenly appearing in sitemaps/RSS.
        if item.published_at is not None:
            age = now_utc - item.published_at.astimezone(timezone.utc)
            if age > timedelta(days=settings.max_item_age_days):
                if not settings.dry_run:
                    state.mark_seen(item, status="stale_skipped", now=now_utc)
                stats.stale_skipped += 1
                print(
                    f"[{item.source_id}] Skipped stale backfill ({item.published_at.date()}): "
                    f"{item.canonical_url}",
                    flush=True,
                )
                continue

        summary = summarizer.summarize(item, article)
        subject = build_subject(item)

        if settings.dry_run or mailer is None:
            print(
                f"[dry-run] WOULD SEND: {subject} | {item.canonical_url} | "
                f"used_ai={summary.used_ai} ({summary.model or summary.fallback_reason})",
                flush=True,
            )
            sent_this_cycle += 1
            stats.sent_alerts += 1
            continue

        try:
            msg_id = mailer.send_release_alert(item, summary, detected_at=now_utc)
        except Exception as exc:
            err_msg = f"SMTP send failed for {item.canonical_url}: {exc}"
            stats.errors.append(err_msg)
            state.record_retry(item.canonical_url, error=err_msg, now=now_utc)
            stats.deferred_retries += 1
            print(f"[{item.source_id}] {err_msg}", flush=True)
            continue

        # Mark seen ONLY after SMTP confirms acceptance!
        state.mark_seen(item, status="sent", now=now_utc)
        state.record_delivery(item.canonical_url, msg_id, now_utc)
        sent_this_cycle += 1
        stats.sent_alerts += 1
        print(
            f"[{item.source_id}] SENT: {subject} | {item.canonical_url} | "
            f"used_ai={summary.used_ai} ({summary.model or summary.fallback_reason})",
            flush=True,
        )

    # Optional dry-run summarization smoke preview (tests full article fetch + OpenAI summary live).
    if settings.dry_run and preview_summarize_limit > 0 and preview_candidates:
        for item in preview_candidates[:preview_summarize_limit]:
            article = _fetch_article(http, item)
            if article.title and item.needs_metadata_fetch:
                item.title = article.title
            if article.published_at and item.published_at is None:
                item.published_at = article.published_at
            summary = summarizer.summarize(item, article)
            print(
                f"[preview] {build_subject(item)}\n"
                f"  URL: {item.canonical_url}\n"
                f"  Article chars: {len(article.body)} (fetch_error={article.fetch_error})\n"
                f"  Summary (used_ai={summary.used_ai}, model={summary.model}, fallback={summary.fallback_reason}):\n"
                f"    {summary.text.replace(chr(10), chr(10) + '    ')}",
                flush=True,
            )

    return stats
