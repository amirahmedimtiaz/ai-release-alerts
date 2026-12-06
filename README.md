# AI Release Alerts (Anthropic & OpenAI)

Automated, low-latency email alerting service for official **Anthropic** and **OpenAI** website releases, announcements, and research posts.

## Monitored Sources

- **Anthropic (`anthropic_site`):**
  - Primary: `https://www.anthropic.com/sitemap.xml` (filtered to `/news/*`, `/research/*`, `/claude/*`, `/features/*`, `/institute/*`, `/project/*`, `/responsible-scaling-policy/*`, and standalone root model/product launch slugs; excludes static legal/careers/events/nav pages).
  - Real-time supplement & fallback: `https://www.anthropic.com/news` and `https://www.anthropic.com/research`.
- **Claude Product Articles (`claude_articles`):**
  - `https://claude.com/resources/articles/rss.xml`
- **OpenAI (`openai_news`):**
  - Primary: `https://openai.com/news/rss.xml` (filtered to `/index/*` announcements, excluding customer stories, webinars, academy, startup stories, and demos).
  - Major-release tagger: `https://openai.com/sitemap.xml/release/` (adds a `MAJOR RELEASE` badge when matched).
  - Fallback: `https://openai.com/news/` HTML if RSS is unavailable.

Intentionally excluded: daily API changelogs, Claude Code / Codex CLI changelogs, and consumer app changelogs.

## Reliability & Architecture

- **Immediate delivery:** Runs as a continuous 5-hour GitHub Actions worker polling every **3 minutes** (`--cycles 100 --interval 180`), with automatic successor handoff (`gh workflow run`) and a `7,27,47 * * * *` cron watchdog.
- **Cloudflare-resilient HTTP:** Tiered fetcher using `curl_cffi` Chrome/Safari TLS impersonation + standard `requests` fallback, plus explicit Cloudflare interstitial challenge detection.
- **Low-cost AI summarization with zero-drop fallback:** Summarizes full server-rendered article text with **`gpt-5-nano`** (`reasoning.effort=low`, `store=False`). If OpenAI or full-article extraction ever fails, the alert still sends immediately with the official excerpt and direct link.
- **Orphan state branch (`alert-state`):** Persists `state.json` cleanly outside `main` using atomic writes, fast-forward pushes with exponential retry, per-source first-run baselining, and strict mark-seen-after-SMTP semantics.
- **Health monitoring:** If any source fails 3 consecutive cycles, sends a rate-limited diagnostic health-alert email (at most once every 6 hours) plus an automatic recovery notice when healthy again.
- **Kill-switch:** Set repository variable `ALERTS_PAUSED=true` to pause scheduled and dispatched runs.

## Required GitHub Secrets

- `EMAIL_SENDER`
- `EMAIL_PASSWORD` (Gmail App Password)
- `EMAIL_RECEIVER` (comma-separated recipients supported)
- `OPENAI_API_KEY`

Optional repository variables: `OPENAI_MODEL` (default `gpt-5-nano`), `OPENAI_REASONING_EFFORT` (default `low`), `ALERTS_PAUSED`.

## Local Usage

```bash
python -m pytest -q
python -m src.worker --dry-run --preview-summaries 2
```
