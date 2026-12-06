from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Callable

from .config import Settings
from .http_client import ResilientHttpClient
from .mailer import GmailMailer
from .pipeline import CycleStats, run_cycle
from .sources import default_sources
from .state import AlertState, GitState, LocalFileState
from .summarizer import OpenAISummarizer

_WATCHED_PATHS = (
    "src/",
    "requirements.txt",
    ".github/workflows/release-alert.yml",
)


def allow_handoff(github_output: str | None = None) -> None:
    """Signal GitHub Actions to launch the successor worker."""
    target = github_output if github_output is not None else os.getenv("GITHUB_OUTPUT", "").strip()
    if not target:
        return
    with open(target, "a", encoding="utf-8") as fh:
        fh.write("handoff=true\n")


def code_changed(repo_dir: Path | None = None) -> bool:
    """Return True if origin/main has newer worker code or dependencies."""
    cwd = repo_dir or Path.cwd()
    try:
        subprocess.run(
            ["git", "fetch", "--quiet", "origin", "main"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        diff = subprocess.run(
            ["git", "diff", "--name-only", "HEAD", "origin/main", "--", *_WATCHED_PATHS],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        changed = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
        if changed:
            print(f"Detected updated code on origin/main ({', '.join(changed)}); handing off early.", flush=True)
            return True
    except Exception as exc:
        print(f"Update check skipped ({exc})", flush=True)
    return False


def _detect_git_remote(repo_dir: Path | None = None) -> str:
    cwd = repo_dir or Path.cwd()
    result = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    remote = result.stdout.strip()
    if not remote:
        raise RuntimeError("Could not determine git origin remote URL")
    return remote


def run_worker_loop(
    *,
    cycles: int,
    interval: int,
    max_hours: float,
    run_one_cycle: Callable[[], CycleStats],
    save_state: Callable[[], bool],
    check_updates: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    handoff_fn: Callable[[], None] = allow_handoff,
) -> int:
    """Run bounded continuous polling cycles with safe checkpointing and handoff."""
    cycles = max(1, cycles)
    deadline = monotonic_fn() + max(0.05, max_hours) * 3600.0
    total_cycles_completed = 0

    for idx in range(1, cycles + 1):
        if check_updates is not None and check_updates():
            handoff_fn()
            return 0

        started = monotonic_fn()
        print(f"=== Cycle {idx}/{cycles} ===", flush=True)

        try:
            stats = run_one_cycle()
        except Exception as exc:
            print(f"FATAL uncaught cycle error on cycle {idx}: {exc}", flush=True)
            # Do NOT set handoff=true on uncaught crash so cron watchdog recovers cleanly.
            remaining = max(0.0, min(deadline - monotonic_fn(), interval - (monotonic_fn() - started)))
            if idx < cycles and remaining > 0:
                sleep_fn(remaining)
            return 1

        try:
            saved = save_state()
            print(
                f"Cycle {idx} summary: ok={stats.sources_ok}, failed={stats.sources_failed}, "
                f"baselined={stats.baselined_items}, new={stats.discovered_new}, "
                f"sent={stats.sent_alerts}, deferred={stats.deferred_retries}, "
                f"state_saved={saved}",
                flush=True,
            )
        except Exception as exc:
            print(f"FATAL checkpoint save error on cycle {idx}: {exc}", flush=True)
            # Fail closed without handoff so external conflict or Git outage never loops.
            return 1

        total_cycles_completed += 1
        elapsed = monotonic_fn() - started
        remaining_budget = deadline - monotonic_fn()
        wait_seconds = max(0.0, min(remaining_budget, interval - elapsed))

        # Sleep after every cycle (including the final one when cycles > 1) so the
        # successor does not double-poll immediately after handoff.
        if cycles > 1 and wait_seconds > 0:
            sleep_fn(wait_seconds)

        if monotonic_fn() >= deadline:
            print(
                f"Reached {max_hours:.2f}h worker deadline after {total_cycles_completed} cycles; handing off.",
                flush=True,
            )
            break

    handoff_fn()
    return 0


def send_live_test_alert(
    *,
    sources,
    http: ResilientHttpClient,
    summarizer: OpenAISummarizer,
    mailer: GmailMailer,
) -> None:
    """Fetch one live latest post, summarize with AI, and send a [TEST] email."""
    from .article_extractor import extract_article_content
    from .mailer import build_subject
    from .models import ArticleContent

    chosen = None
    # Prefer OpenAI RSS (has immediate pubDate + recent flagship posts), fall back to any source.
    for source in reversed(list(sources)):
        try:
            res = source.fetch(http)
            if res.items:
                chosen = res.items[0]
                break
        except Exception:
            continue
    if chosen is None:
        raise RuntimeError("Could not fetch any live item for test alert")

    try:
        resp = http.get(chosen.url)
        article = extract_article_content(resp.text)
        if article.title and chosen.needs_metadata_fetch:
            chosen.title = article.title
        if article.published_at and chosen.published_at is None:
            chosen.published_at = article.published_at
        if article.description and not chosen.excerpt:
            chosen.excerpt = article.description
    except Exception as exc:
        article = ArticleContent(fetch_error=str(exc))

    summary = summarizer.summarize(chosen, article)
    chosen.title = f"[TEST] {chosen.title}"
    msg_id = mailer.send_release_alert(chosen, summary)
    print(
        f"[test-alert] SENT: {build_subject(chosen)} | {chosen.canonical_url} | "
        f"used_ai={summary.used_ai} ({summary.model or summary.fallback_reason}) | msg_id={msg_id}",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous Anthropic & OpenAI release alert worker")
    parser.add_argument("--cycles", type=int, default=None, help="Polling cycles before handoff (default from env or 100)")
    parser.add_argument("--interval", type=int, default=None, help="Seconds between cycles (default from env or 180)")
    parser.add_argument("--max-hours", type=float, default=None, help="Maximum runtime in hours before handoff (default 5.0)")
    parser.add_argument("--dry-run", action="store_true", help="Discover and print without sending emails or pushing state")
    parser.add_argument("--preview-summaries", type=int, default=0, help="In --dry-run, run live AI summary preview on N latest items")
    parser.add_argument("--send-test-email", action="store_true", help="Send one live [TEST] release email using the latest post to verify AI + SMTP end-to-end")
    parser.add_argument("--state-file", type=str, default=None, help="Local JSON state file path (overrides Git state branch)")
    parser.add_argument("--remote", type=str, default=None, help="Git remote URL for orphan alert-state branch")
    parser.add_argument("--no-update-check", action="store_true", help="Skip checking origin/main for code updates each cycle")
    parser.add_argument("--env-file", type=str, default=None, help="Optional path to .env file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = Settings.from_env(dry_run=args.dry_run, env_file=args.env_file)

    cycles = 1 if args.dry_run and args.cycles is None else (args.cycles or settings.worker_cycles)
    interval = args.interval if args.interval is not None else settings.poll_interval_seconds
    max_hours = args.max_hours if args.max_hours is not None else settings.worker_max_hours

    http = ResilientHttpClient(timeout=settings.http_timeout_seconds)
    sources = default_sources()
    summarizer = OpenAISummarizer(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        reasoning_effort=settings.openai_reasoning_effort,
        max_output_tokens=settings.openai_max_output_tokens,
    )
    mailer = (
        None
        if settings.dry_run
        else GmailMailer(
            sender=settings.email_sender,
            password=settings.email_password,
            receivers=settings.email_receivers,
            smtp_host=settings.smtp_host,
            smtp_port=settings.smtp_port,
            smtp_ssl=settings.smtp_ssl,
        )
    )

    if args.send_test_email:
        if mailer is None:
            raise ValueError("--send-test-email cannot be combined with --dry-run")
        send_live_test_alert(sources=sources, http=http, summarizer=summarizer, mailer=mailer)

    if settings.dry_run and not args.state_file:
        state = AlertState()
        run_cycle(
            settings=settings,
            state=state,
            sources=sources,
            http=http,
            summarizer=summarizer,
            mailer=None,
            preview_summarize_limit=args.preview_summaries,
        )
        return 0

    if args.state_file:
        backend = LocalFileState(args.state_file)
        state = backend.load()
        check_fn = None if (args.no_update_check or settings.dry_run) else code_changed
        return run_worker_loop(
            cycles=cycles,
            interval=interval,
            max_hours=max_hours,
            run_one_cycle=lambda: run_cycle(
                settings=settings,
                state=state,
                sources=sources,
                http=http,
                summarizer=summarizer,
                mailer=mailer,
                preview_summarize_limit=args.preview_summaries,
            ),
            save_state=(lambda: False) if settings.dry_run else (lambda: backend.save(state)),
            check_updates=check_fn,
        )

    remote = args.remote or _detect_git_remote()
    with tempfile.TemporaryDirectory(prefix="ai-release-state-") as tmp_dir:
        git_state = GitState(tmp_dir, remote, branch=settings.state_branch)
        state = git_state.load()
        check_fn = None if args.no_update_check else code_changed
        return run_worker_loop(
            cycles=cycles,
            interval=interval,
            max_hours=max_hours,
            run_one_cycle=lambda: run_cycle(
                settings=settings,
                state=state,
                sources=sources,
                http=http,
                summarizer=summarizer,
                mailer=mailer,
            ),
            save_state=lambda: git_state.save(state),
            check_updates=check_fn,
        )


if __name__ == "__main__":
    sys.exit(main())
