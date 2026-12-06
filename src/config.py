from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _parse_receivers(raw: str) -> tuple[str, ...]:
    return tuple(addr.strip() for addr in raw.split(",") if addr.strip())


@dataclass(frozen=True, slots=True)
class Settings:
    email_sender: str
    email_password: str
    email_receivers: tuple[str, ...]
    openai_api_key: str
    openai_model: str = "gpt-5-nano"
    openai_reasoning_effort: str = "low"
    openai_max_output_tokens: int = 650
    poll_interval_seconds: int = 180
    worker_cycles: int = 100
    worker_max_hours: float = 5.0
    http_timeout_seconds: int = 25
    max_item_age_days: int = 14
    max_emails_per_cycle: int = 8
    max_emails_per_day: int = 40
    max_retry_age_hours: int = 48
    health_alert_threshold: int = 3
    health_alert_cooldown_hours: int = 6
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    smtp_ssl: bool = True
    state_branch: str = "alert-state"
    dry_run: bool = False

    @classmethod
    def from_env(cls, *, dry_run: bool = False, env_file: str | Path | None = None) -> "Settings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        sender = os.getenv("EMAIL_SENDER", "").strip()
        password = os.getenv("EMAIL_PASSWORD", "").strip()
        receivers = _parse_receivers(os.getenv("EMAIL_RECEIVER", ""))
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not dry_run:
            missing = []
            if not sender:
                missing.append("EMAIL_SENDER")
            if not password:
                missing.append("EMAIL_PASSWORD")
            if not receivers:
                missing.append("EMAIL_RECEIVER")
            if missing:
                raise ValueError(f"Missing required email configuration: {', '.join(missing)}")

        return cls(
            email_sender=sender,
            email_password=password,
            email_receivers=receivers,
            openai_api_key=openai_key,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5-nano").strip() or "gpt-5-nano",
            openai_reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "low").strip() or "low",
            openai_max_output_tokens=_env_int("OPENAI_MAX_OUTPUT_TOKENS", 650),
            poll_interval_seconds=_env_int("POLL_INTERVAL_SECONDS", 180),
            worker_cycles=_env_int("WORKER_CYCLES", 100),
            worker_max_hours=float(os.getenv("WORKER_MAX_HOURS", "5.0").strip() or "5.0"),
            http_timeout_seconds=_env_int("HTTP_TIMEOUT_SECONDS", 25),
            max_item_age_days=_env_int("MAX_ITEM_AGE_DAYS", 14),
            max_emails_per_cycle=_env_int("MAX_EMAILS_PER_CYCLE", 8),
            max_emails_per_day=_env_int("MAX_EMAILS_PER_DAY", 40),
            max_retry_age_hours=_env_int("MAX_RETRY_AGE_HOURS", 48),
            health_alert_threshold=_env_int("HEALTH_ALERT_THRESHOLD", 3),
            health_alert_cooldown_hours=_env_int("HEALTH_ALERT_COOLDOWN_HOURS", 6),
            smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com",
            smtp_port=_env_int("SMTP_PORT", 465),
            smtp_ssl=_env_bool("SMTP_SSL", True),
            state_branch=os.getenv("STATE_BRANCH", "alert-state").strip() or "alert-state",
            dry_run=dry_run,
        )
