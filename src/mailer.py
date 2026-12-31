from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
import hashlib
import os
from html import escape
import re
import smtplib
import ssl
import time
from typing import Callable
from zoneinfo import ZoneInfo

from .models import ReleaseItem, SummaryResult, utc_now

_JST = ZoneInfo("Asia/Tokyo")

_BRAND_STYLES = {
    "Anthropic": {
        "header_bg": "#1f1b18",
        "eyebrow_color": "#f3b095",
        "accent_bg": "#fdf6f3",
        "accent_border": "#d97757",
        "accent_label": "#a94e32",
        "button_bg": "#c86442",
    },
    "OpenAI": {
        "header_bg": "#0f172a",
        "eyebrow_color": "#6ee7b7",
        "accent_bg": "#f2fbf7",
        "accent_border": "#10a37f",
        "accent_label": "#0d7a5f",
        "button_bg": "#0d8a6a",
    },
}


def deterministic_message_id(identity: str, domain: str = "ai-release-alerts.local") -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return f"<{digest}@{domain}>"


def format_timestamp_label(dt: datetime | None, *, fallback_detected_at: datetime | None = None) -> str:
    if dt is not None:
        utc_dt = dt.astimezone(timezone.utc)
        jst_dt = utc_dt.astimezone(_JST)
        return f"Published {jst_dt.strftime('%d %b %Y, %H:%M JST')} ({utc_dt.strftime('%H:%M UTC')})"
    detected = (fallback_detected_at or utc_now()).astimezone(_JST)
    return f"Detected {detected.strftime('%d %b %Y, %H:%M JST')} (publish time not listed)"


def build_subject(item: ReleaseItem) -> str:
    if item.is_major_release:
        prefix = f"[{item.provider} · Major Release]"
    elif item.category and item.category.lower() not in ("announcement",):
        prefix = f"[{item.provider} · {item.category}]"
    else:
        prefix = f"[{item.provider}]"
    return f"{prefix} {item.title}".strip()


def _format_summary_inline(text: str) -> str:
    escaped = escape(text)
    rendered = re.sub(
        r"\*\*(.+?)\*\*",
        r'<strong style="font-weight:700;color:#172033">\1</strong>',
        escaped,
    )
    return rendered.replace("**", "")


def _summary_section(item: str, label_color: str) -> str | None:
    plain_item = item.replace("**", "").strip()
    match = re.match(
        r"^(What happened|What's new|Key details|Why it matters)\s*:\s*(.+)$",
        plain_item,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    raw_label = match.group(1).lower()
    heading = {
        "what happened": "What happened",
        "what's new": "What happened",
        "key details": "Key details",
        "why it matters": "Why it matters",
    }[raw_label]
    body = _format_summary_inline(match.group(2))
    return (
        f'<div style="margin:0 0 14px">'
        f'<p style="margin:0 0 4px;color:{label_color};font-size:13px;font-weight:700;letter-spacing:0.02em">{heading}</p>'
        f'<p style="margin:0;color:#27364d;font-size:15px;line-height:1.6">{body}</p>'
        f"</div>"
    )


def _render_summary_html(summary: str, label_color: str) -> str:
    lines = [line.strip() for line in summary.strip().splitlines() if line.strip()]
    items = [re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", line) for line in lines]
    sections = [_summary_section(line, label_color) for line in items]
    if items and all(sec is not None for sec in sections):
        return "".join(sec for sec in sections if sec is not None)
    if len(items) > 1:
        rendered_items = "".join(
            f'<li style="margin:0 0 8px;color:#27364d;font-size:15px;line-height:1.55">{_format_summary_inline(line)}</li>'
            for line in items
        )
        return f'<ul style="margin:0;padding:0 0 0 20px">{rendered_items}</ul>'
    text = _format_summary_inline(items[0] if items else "Summary unavailable.")
    return f'<p style="margin:0;color:#27364d;font-size:15px;line-height:1.6">{text}</p>'


def render_text_alert(item: ReleaseItem, summary: SummaryResult, *, detected_at: datetime | None = None) -> str:
    label = f"AI summary ({summary.model}):" if summary.used_ai else "Official excerpt / availability:"
    lines = [
        item.title,
        "",
        f"Provider: {item.provider} · {item.category}",
        format_timestamp_label(item.published_at, fallback_detected_at=detected_at),
        f"URL: {item.canonical_url}",
        "",
        label,
        summary.text.strip(),
    ]
    if not summary.used_ai and os.getenv("DEFER_TO_CODEX") == "1":
        lines.extend(["", "Codex summary pending. It will follow in this thread."])
    elif not summary.used_ai and summary.fallback_reason:
        lines.extend(["", f"Note: AI summary unavailable ({summary.fallback_reason})."])
    lines.extend(["", f"Read official post: {item.canonical_url}"])
    return "\n".join(lines)


def render_html_alert(item: ReleaseItem, summary: SummaryResult, *, detected_at: datetime | None = None) -> str:
    style = _BRAND_STYLES.get(item.provider, _BRAND_STYLES["OpenAI"])
    title = escape(item.title)
    url = escape(item.canonical_url, quote=True)
    provider = escape(item.provider)
    category = escape(item.category)
    timestamp_label = escape(format_timestamp_label(item.published_at, fallback_detected_at=detected_at))
    summary_label = f"AI summary · {escape(summary.model or '')}" if summary.used_ai else "Official excerpt"
    summary_html = _render_summary_html(summary.text, style["accent_label"])

    major_badge = ""
    if item.is_major_release:
        major_badge = (
            '<span style="display:inline-block;margin-left:8px;padding:3px 8px;'
            'background:#f59e0b;color:#111827;font-size:11px;font-weight:700;'
            'letter-spacing:0.06em;border-radius:4px;vertical-align:middle">MAJOR RELEASE</span>'
        )

    fallback_note = ""
    if not summary.used_ai and os.getenv("DEFER_TO_CODEX") == "1":
        fallback_note = "<p>Codex summary pending. It will follow in this thread.</p>"
    elif not summary.used_ai and summary.fallback_reason:
        fallback_note = (
            f'<p style="margin:12px 0 0;color:#667085;font-size:12px;line-height:1.5">'
            f'AI summary was temporarily skipped ({escape(summary.fallback_reason)}); showing official excerpt so this alert was not delayed.'
            f"</p>"
        )

    footer = (
        "Automated release alert with a low-cost AI summary. The official post remains the authority."
        if summary.used_ai
        else "Automated release alert. The official post remains the authority."
    )

    return f"""<!doctype html>
<html lang="en">
  <body style="margin:0;padding:0;background:#f4f6f8;color:#172033;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;-webkit-font-smoothing:antialiased">
    <div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent">{provider}: {title}</div>
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="width:100%;background:#f4f6f8">
      <tr>
        <td align="center" style="padding:28px 16px">
          <table role="presentation" width="600" cellpadding="0" cellspacing="0" border="0" style="width:100%;max-width:600px;background:#ffffff;border:1px solid #e5e9ef;border-radius:14px;overflow:hidden">
            <tr>
              <td style="padding:22px 28px 20px;background:{style['header_bg']}">
                <p style="margin:0 0 7px;color:{style['eyebrow_color']};font-size:12px;font-weight:700;letter-spacing:0.09em;text-transform:uppercase">{provider} · {category}{major_badge}</p>
                <p style="margin:0;color:#ffffff;font-size:18px;font-weight:700;line-height:1.3">New Official Release</p>
              </td>
            </tr>
            <tr>
              <td style="padding:28px">
                <h1 style="margin:0 0 10px;color:#172033;font-size:23px;font-weight:700;line-height:1.28;letter-spacing:-0.01em">{title}</h1>
                <p style="margin:0 0 24px;color:#667085;font-size:14px;line-height:1.5">{timestamp_label}</p>

                <div style="margin:0 0 24px;padding:18px 20px;background:{style['accent_bg']};border-left:4px solid {style['accent_border']};border-radius:0 8px 8px 0">
                  <p style="margin:0 0 11px;color:{style['accent_label']};font-size:12px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase">{summary_label}</p>
                  {summary_html}
                  {fallback_note}
                </div>

                <table role="presentation" cellpadding="0" cellspacing="0" border="0">
                  <tr>
                    <td align="center" bgcolor="{style['button_bg']}" style="border-radius:8px">
                      <a href="{url}" style="display:inline-block;padding:13px 18px;color:#ffffff;font-size:15px;font-weight:700;line-height:1;text-decoration:none">Read official post&nbsp;&rarr;</a>
                    </td>
                  </tr>
                </table>

                <p style="margin:24px 0 0;color:#8a94a6;font-size:12px;line-height:1.5">{footer}</p>
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>"""


def render_health_email(
    *,
    source_id: str,
    provider: str,
    consecutive_failures: int,
    error: str,
    recovered: bool = False,
    now: datetime | None = None,
) -> tuple[str, str, str]:
    ts = (now or utc_now()).astimezone(_JST).strftime("%d %b %Y, %H:%M JST")
    if recovered:
        subject = f"[AI Release Alerts · Recovered] {provider} ({source_id}) is healthy again"
        text = (
            f"Source {source_id} ({provider}) has recovered as of {ts}.\n"
            f"Normal monitoring has resumed."
        )
        html = f"""<!doctype html>
<html lang="en">
  <body style="margin:0;padding:24px;background:#f4f6f8;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;color:#172033">
    <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #d1fae5;border-radius:12px;overflow:hidden">
      <div style="padding:18px 24px;background:#065f46;color:#ffffff;font-weight:700;font-size:16px">AI Release Alerts · Source Recovered</div>
      <div style="padding:22px 24px;font-size:15px;line-height:1.6">
        <p style="margin:0 0 10px"><strong>{escape(provider)}</strong> (<code>{escape(source_id)}</code>) is responding normally again as of {escape(ts)}.</p>
        <p style="margin:0;color:#475467">Automated monitoring has resumed without any lost seen-state.</p>
      </div>
    </div>
  </body>
</html>"""
        return subject, text, html

    subject = f"[AI Release Alerts · Health Alert] {provider} ({source_id}) failed {consecutive_failures}x"
    text = "\n".join(
        [
            f"Source: {provider} ({source_id})",
            f"Time: {ts}",
            f"Consecutive failures: {consecutive_failures}",
            f"Last error: {error}",
            "",
            "Seen state was NOT modified. Check GitHub Actions logs if this persists.",
        ]
    )
    html = f"""<!doctype html>
<html lang="en">
  <body style="margin:0;padding:24px;background:#f4f6f8;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif;color:#172033">
    <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #fecaca;border-radius:12px;overflow:hidden">
      <div style="padding:18px 24px;background:#991b1b;color:#ffffff;font-weight:700;font-size:16px">AI Release Alerts · Source Health Warning</div>
      <div style="padding:22px 24px;font-size:15px;line-height:1.6">
        <p style="margin:0 0 10px"><strong>{escape(provider)}</strong> (<code>{escape(source_id)}</code>) failed <strong>{consecutive_failures}</strong> consecutive polls as of {escape(ts)}.</p>
        <div style="margin:14px 0;padding:12px 14px;background:#fef2f2;border-left:4px solid #dc2626;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;color:#7f1d1d">{escape(error)}</div>
        <p style="margin:0;color:#475467;font-size:13px">Seen state was preserved safely. Another reminder will not be sent for at least 6 hours unless the source recovers.</p>
      </div>
    </div>
  </body>
</html>"""
    return subject, text, html


@dataclass(slots=True)
class GmailMailer:
    sender: str
    password: str
    receivers: tuple[str, ...]
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_ssl: bool = True
    timeout_seconds: int = 30
    sleep_fn: Callable[[float], None] = time.sleep

    def _build_message(self, *, subject: str, text: str, html: str, message_id: str) -> EmailMessage:
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = ", ".join(self.receivers)
        message["Subject"] = subject
        message["Message-ID"] = message_id
        message.set_content(text)
        message.add_alternative(html, subtype="html")
        return message

    def _deliver(self, message: EmailMessage) -> None:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                if self.smtp_ssl:
                    ctx = ssl.create_default_context()
                    with smtplib.SMTP_SSL(
                        self.smtp_host,
                        self.smtp_port,
                        context=ctx,
                        timeout=self.timeout_seconds,
                    ) as smtp:
                        smtp.login(self.sender, self.password)
                        refused = smtp.send_message(message)
                else:
                    with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=self.timeout_seconds) as smtp:
                        smtp.ehlo()
                        smtp.starttls(context=ssl.create_default_context())
                        smtp.ehlo()
                        smtp.login(self.sender, self.password)
                        refused = smtp.send_message(message)
                if refused:
                    raise smtplib.SMTPRecipientsRefused(refused)
                return
            except (smtplib.SMTPException, OSError) as exc:
                last_exc = exc
                if attempt == 0:
                    self.sleep_fn(3.0)
        assert last_exc is not None
        raise last_exc

    def send_release_alert(
        self,
        item: ReleaseItem,
        summary: SummaryResult,
        *,
        detected_at: datetime | None = None,
    ) -> str:
        msg_id = deterministic_message_id(item.canonical_url)
        message = self._build_message(
            subject=build_subject(item),
            text=render_text_alert(item, summary, detected_at=detected_at),
            html=render_html_alert(item, summary, detected_at=detected_at),
            message_id=msg_id,
        )
        self._deliver(message)
        return msg_id

    def send_health_alert(
        self,
        *,
        source_id: str,
        provider: str,
        consecutive_failures: int,
        error: str,
        now: datetime | None = None,
    ) -> str:
        ts_now = now or utc_now()
        subject, text, html = render_health_email(
            source_id=source_id,
            provider=provider,
            consecutive_failures=consecutive_failures,
            error=error,
            recovered=False,
            now=ts_now,
        )
        msg_id = deterministic_message_id(f"health:{source_id}:{ts_now.strftime('%Y%m%d%H')}")
        self._deliver(self._build_message(subject=subject, text=text, html=html, message_id=msg_id))
        return msg_id

    def send_health_recovery(
        self,
        *,
        source_id: str,
        provider: str,
        now: datetime | None = None,
    ) -> str:
        ts_now = now or utc_now()
        subject, text, html = render_health_email(
            source_id=source_id,
            provider=provider,
            consecutive_failures=0,
            error="",
            recovered=True,
            now=ts_now,
        )
        msg_id = deterministic_message_id(f"recovery:{source_id}:{ts_now.isoformat()}")
        self._deliver(self._build_message(subject=subject, text=text, html=html, message_id=msg_id))
        return msg_id
