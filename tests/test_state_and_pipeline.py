from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess

import pytest

from src.config import Settings
from src.http_client import HttpFetchError, HttpResponse
from src.models import ReleaseItem, SourceFetchResult, SummaryResult
from src.pipeline import run_cycle
from src.sources import SourceFetchError
from src.state import AlertState, GitState


def _test_settings(*, dry_run: bool = False) -> Settings:
    return Settings(
        email_sender="bot@example.com",
        email_password="secret",
        email_receivers=("user@example.com",),
        openai_api_key="test-key",
        dry_run=dry_run,
        health_alert_threshold=3,
        health_alert_cooldown_hours=6,
    )


@dataclass
class FakeSource:
    source_id: str
    provider: str
    items: list[ReleaseItem] | Exception

    def fetch(self, http) -> SourceFetchResult:
        if isinstance(self.items, Exception):
            raise self.items
        return SourceFetchResult(source_id=self.source_id, provider=self.provider, items=list(self.items))


@dataclass
class FakeHttp:
    pages: dict[str, str | Exception] = field(default_factory=dict)

    def get(self, url: str, *, accept: str | None = None) -> HttpResponse:
        val = self.pages.get(url)
        if isinstance(val, Exception):
            raise val
        if val is None:
            raise HttpFetchError(f"404 {url}", status_code=404)
        return HttpResponse(url=url, status_code=200, text=val, headers={}, backend="fake")


class FakeSummarizer:
    def summarize(self, item, article) -> SummaryResult:
        return SummaryResult(
            text=f"What happened: {item.title}\nKey details: Verified.\nWhy it matters: Important.",
            used_ai=True,
            model="gpt-5-nano",
        )


@dataclass
class FakeMailer:
    fail_urls: set[str] = field(default_factory=set)
    sent_items: list[ReleaseItem] = field(default_factory=list)
    health_alerts: list[str] = field(default_factory=list)
    recoveries: list[str] = field(default_factory=list)

    def send_release_alert(self, item: ReleaseItem, summary: SummaryResult, *, detected_at=None) -> str:
        if item.canonical_url in self.fail_urls:
            raise RuntimeError("SMTP transient failure")
        self.sent_items.append(item)
        return f"<msg-{len(self.sent_items)}@test>"

    def send_health_alert(self, *, source_id: str, provider: str, consecutive_failures: int, error: str, now=None) -> str:
        self.health_alerts.append(f"{source_id}:{consecutive_failures}")
        return "<health@test>"

    def send_health_recovery(self, *, source_id: str, provider: str, now=None) -> str:
        self.recoveries.append(source_id)
        return "<recovery@test>"


def test_baseline_then_immediate_alert_and_mark_seen_after_smtp() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    state = AlertState()
    existing = ReleaseItem(
        source_id="openai_news",
        provider="OpenAI",
        url="https://openai.com/index/old-post",
        canonical_url="https://openai.com/index/old-post",
        title="Old Post",
        published_at=now - timedelta(days=1),
    )
    mailer = FakeMailer()
    http = FakeHttp()

    # Cycle 1: baseline only (no emails sent!)
    s1 = run_cycle(
        settings=_test_settings(),
        state=state,
        sources=[FakeSource("openai_news", "OpenAI", [existing])],
        http=http,  # type: ignore[arg-type]
        summarizer=FakeSummarizer(),  # type: ignore[arg-type]
        mailer=mailer,  # type: ignore[arg-type]
        now=now,
    )
    assert s1.baselined_items == 1
    assert s1.sent_alerts == 0
    assert state.is_seen(existing.canonical_url)

    # Cycle 2: new item appears, SMTP fails first -> NOT marked seen!
    fresh = ReleaseItem(
        source_id="openai_news",
        provider="OpenAI",
        url="https://openai.com/index/new-launch",
        canonical_url="https://openai.com/index/new-launch",
        title="Introducing GPT-7",
        published_at=now + timedelta(minutes=3),
        excerpt="New frontier release.",
    )
    mailer.fail_urls.add(fresh.canonical_url)
    s2 = run_cycle(
        settings=_test_settings(),
        state=state,
        sources=[FakeSource("openai_news", "OpenAI", [existing, fresh])],
        http=http,  # type: ignore[arg-type]
        summarizer=FakeSummarizer(),  # type: ignore[arg-type]
        mailer=mailer,  # type: ignore[arg-type]
        now=now + timedelta(minutes=3),
    )
    assert s2.sent_alerts == 0
    assert s2.deferred_retries == 1
    assert not state.is_seen(fresh.canonical_url)

    # Cycle 3: SMTP succeeds -> delivered once & marked seen!
    mailer.fail_urls.clear()
    s3 = run_cycle(
        settings=_test_settings(),
        state=state,
        sources=[FakeSource("openai_news", "OpenAI", [existing, fresh])],
        http=http,  # type: ignore[arg-type]
        summarizer=FakeSummarizer(),  # type: ignore[arg-type]
        mailer=mailer,  # type: ignore[arg-type]
        now=now + timedelta(minutes=6),
    )
    assert s3.sent_alerts == 1
    assert len(mailer.sent_items) == 1
    assert state.is_seen(fresh.canonical_url)
    assert fresh.canonical_url not in state.pending_retries


def test_stale_backfill_is_skipped_and_sources_are_isolated() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    state = AlertState()
    state.mark_source_initialized("anthropic_site", now - timedelta(days=1))
    state.mark_source_initialized("openai_news", now - timedelta(days=1))

    stale_item = ReleaseItem(
        source_id="anthropic_site",
        provider="Anthropic",
        url="https://www.anthropic.com/news/ancient-post",
        canonical_url="https://www.anthropic.com/news/ancient-post",
        title="Ancient Post",
        needs_metadata_fetch=True,
    )
    http = FakeHttp(
        pages={
            stale_item.url: '<html><head><meta property="og:title" content="Ancient Post" />'
            '<meta property="article:published_time" content="2025-05-01T00:00:00Z" /></head>'
            "<body><main><p>An older backfilled post that appeared in the sitemap today.</p></main></body></html>"
        }
    )
    mailer = FakeMailer()
    stats = run_cycle(
        settings=_test_settings(),
        state=state,
        sources=[
            FakeSource("anthropic_site", "Anthropic", [stale_item]),
            FakeSource("openai_news", "OpenAI", SourceFetchError("Cloudflare 403")),
        ],
        http=http,  # type: ignore[arg-type]
        summarizer=FakeSummarizer(),  # type: ignore[arg-type]
        mailer=mailer,  # type: ignore[arg-type]
        now=now,
    )
    assert stats.sources_ok == 1
    assert stats.sources_failed == 1
    assert stats.stale_skipped == 1
    assert stats.sent_alerts == 0
    assert state.seen_items[stale_item.canonical_url]["status"] == "stale_skipped"


def test_health_alert_threshold_cooldown_and_recovery() -> None:
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    state = AlertState()
    mailer = FakeMailer()
    broken = FakeSource("openai_news", "OpenAI", SourceFetchError("403 blocked"))

    for i in range(4):
        run_cycle(
            settings=_test_settings(),
            state=state,
            sources=[broken],
            http=FakeHttp(),  # type: ignore[arg-type]
            summarizer=FakeSummarizer(),  # type: ignore[arg-type]
            mailer=mailer,  # type: ignore[arg-type]
            now=now + timedelta(minutes=3 * i),
        )
    # Alert fired once on failure #3, suppressed on #4 by 6h cooldown
    assert mailer.health_alerts == ["openai_news:3"]
    assert mailer.recoveries == []

    # Source recovers -> recovery email sent once
    healthy = FakeSource(
        "openai_news",
        "OpenAI",
        [
            ReleaseItem(
                source_id="openai_news",
                provider="OpenAI",
                url="https://openai.com/index/ok",
                canonical_url="https://openai.com/index/ok",
                title="OK",
            )
        ],
    )
    run_cycle(
        settings=_test_settings(),
        state=state,
        sources=[healthy],
        http=FakeHttp(),  # type: ignore[arg-type]
        summarizer=FakeSummarizer(),  # type: ignore[arg-type]
        mailer=mailer,  # type: ignore[arg-type]
        now=now + timedelta(minutes=15),
    )
    assert mailer.recoveries == ["openai_news"]


def test_idle_cycles_in_same_hour_do_not_mutate_state() -> None:
    t0 = datetime(2026, 12, 6, 14, 10, tzinfo=timezone.utc)
    state = AlertState()
    item = ReleaseItem(
        source_id="openai_news",
        provider="OpenAI",
        url="https://openai.com/index/a",
        canonical_url="https://openai.com/index/a",
        title="A",
    )
    src = FakeSource("openai_news", "OpenAI", [item])
    # Baseline
    run_cycle(settings=_test_settings(), state=state, sources=[src], http=FakeHttp(), summarizer=FakeSummarizer(), mailer=FakeMailer(), now=t0)  # type: ignore[arg-type]
    # Quiet cycle 1 in hour 14
    run_cycle(settings=_test_settings(), state=state, sources=[src], http=FakeHttp(), summarizer=FakeSummarizer(), mailer=FakeMailer(), now=t0 + timedelta(minutes=3))  # type: ignore[arg-type]
    snap1 = state.to_json()
    # Quiet cycle 2 in same hour 14 -> byte-identical state!
    run_cycle(settings=_test_settings(), state=state, sources=[src], http=FakeHttp(), summarizer=FakeSummarizer(), mailer=FakeMailer(), now=t0 + timedelta(minutes=6))  # type: ignore[arg-type]
    assert state.to_json() == snap1
    # Next UTC hour -> heartbeat updates cleanly
    run_cycle(settings=_test_settings(), state=state, sources=[src], http=FakeHttp(), summarizer=FakeSummarizer(), mailer=FakeMailer(), now=t0 + timedelta(hours=1))  # type: ignore[arg-type]
    assert state.to_json() != snap1


def test_git_state_orphan_branch_roundtrip_and_conflict_fail_closed(tmp_path: Path) -> None:
    bare_remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare_remote)], check=True, capture_output=True)

    gs1 = GitState(tmp_path / "w1", str(bare_remote), sleep_fn=lambda _: None)
    state1 = gs1.load()
    assert state1.seen_items == {}
    state1.mark_source_initialized("openai_news", datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc))
    assert gs1.save(state1) is True
    # Saving identical state is a no-op
    assert gs1.save(state1) is False

    # Second clone sees persisted state
    gs2 = GitState(tmp_path / "w2", str(bare_remote), sleep_fn=lambda _: None)
    state2 = gs2.load()
    assert state2.is_source_initialized("openai_news")

    # Concurrent update on gs1 causes non-fast-forward conflict on gs2 (fails closed, never force-pushes)
    state1.mark_source_initialized("anthropic_site", datetime(2026, 12, 6, 12, 5, tzinfo=timezone.utc))
    assert gs1.save(state1) is True

    state2.mark_source_initialized("claude_articles", datetime(2026, 12, 6, 12, 6, tzinfo=timezone.utc))
    with pytest.raises(subprocess.CalledProcessError):
        gs2.save(state2)
