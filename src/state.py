from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable

from .models import ReleaseItem, utc_now

_SCHEMA_VERSION = 1


@dataclass
class AlertState:
    schema_version: int = _SCHEMA_VERSION
    initialized_sources: dict[str, str] = field(default_factory=dict)
    seen_items: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_retries: dict[str, dict[str, Any]] = field(default_factory=dict)
    source_health: dict[str, dict[str, Any]] = field(default_factory=dict)
    deliveries: list[dict[str, str]] = field(default_factory=list)
    heartbeat_hour: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "initialized_sources": dict(sorted(self.initialized_sources.items())),
            "seen_items": dict(sorted(self.seen_items.items())),
            "pending_retries": dict(sorted(self.pending_retries.items())),
            "source_health": dict(sorted(self.source_health.items())),
            "deliveries": list(self.deliveries),
            "heartbeat_hour": self.heartbeat_hour,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AlertState":
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(f"Unsupported state schema_version: {payload.get('schema_version')!r}")
        return cls(
            schema_version=_SCHEMA_VERSION,
            initialized_sources=dict(payload.get("initialized_sources") or {}),
            seen_items=dict(payload.get("seen_items") or {}),
            pending_retries=dict(payload.get("pending_retries") or {}),
            source_health=dict(payload.get("source_health") or {}),
            deliveries=list(payload.get("deliveries") or []),
            heartbeat_hour=payload.get("heartbeat_hour"),
        )

    def is_source_initialized(self, source_id: str) -> bool:
        return source_id in self.initialized_sources

    def mark_source_initialized(self, source_id: str, now: datetime) -> None:
        self.initialized_sources[source_id] = now.astimezone(timezone.utc).isoformat()

    def is_seen(self, canonical_url: str) -> bool:
        return canonical_url in self.seen_items

    def mark_seen(self, item: ReleaseItem, *, status: str, now: datetime) -> None:
        self.seen_items[item.canonical_url] = {
            "source_id": item.source_id,
            "provider": item.provider,
            "title": item.title,
            "published_at": item.published_at.astimezone(timezone.utc).isoformat() if item.published_at else None,
            "first_seen_at": now.astimezone(timezone.utc).isoformat(),
            "status": status,
        }
        self.pending_retries.pop(item.canonical_url, None)

    def record_retry(self, canonical_url: str, *, error: str, now: datetime) -> dict[str, Any]:
        now_iso = now.astimezone(timezone.utc).isoformat()
        existing = self.pending_retries.get(canonical_url)
        if existing is None:
            entry = {
                "first_seen_at": now_iso,
                "attempts": 1,
                "last_attempted_at": now_iso,
                "last_error": error[:400],
            }
        else:
            entry = {
                "first_seen_at": existing.get("first_seen_at", now_iso),
                "attempts": int(existing.get("attempts", 0)) + 1,
                "last_attempted_at": now_iso,
                "last_error": error[:400],
            }
        self.pending_retries[canonical_url] = entry
        return entry

    def retry_entry(self, canonical_url: str) -> dict[str, Any] | None:
        return self.pending_retries.get(canonical_url)

    def record_delivery(self, canonical_url: str, message_id: str, now: datetime) -> None:
        now_utc = now.astimezone(timezone.utc)
        self.deliveries.append(
            {
                "url": canonical_url,
                "message_id": message_id,
                "sent_at": now_utc.isoformat(),
            }
        )
        self.prune_deliveries(now_utc)

    def prune_deliveries(self, now: datetime) -> None:
        cutoff = (now.astimezone(timezone.utc) - timedelta(hours=48)).isoformat()
        self.deliveries = [d for d in self.deliveries if d.get("sent_at", "") >= cutoff]

    def sent_last_24h(self, now: datetime) -> int:
        cutoff = (now.astimezone(timezone.utc) - timedelta(hours=24)).isoformat()
        return sum(1 for d in self.deliveries if d.get("sent_at", "") >= cutoff)

    def get_source_health(self, source_id: str, provider: str) -> dict[str, Any]:
        entry = self.source_health.setdefault(
            source_id,
            {
                "provider": provider,
                "consecutive_failures": 0,
                "last_ok_at": None,
                "last_error": "",
                "last_alerted_at": None,
                "alert_active": False,
            },
        )
        entry["provider"] = provider
        return entry

    def touch_heartbeat(self, now: datetime) -> None:
        self.heartbeat_hour = now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H")


class LocalFileState:
    """Persist AlertState to a local JSON file with atomic writes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> AlertState:
        if not self.path.exists():
            return AlertState()
        return AlertState.from_dict(json.loads(self.path.read_text(encoding="utf-8")))

    def save(self, state: AlertState) -> bool:
        content = state.to_json()
        if self.path.exists() and self.path.read_text(encoding="utf-8") == content:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(self.path)
        return True


class GitState:
    """Isolated orphan Git branch state backend (fast-forward only, never force-pushed)."""

    def __init__(
        self,
        directory: str | Path,
        remote: str,
        *,
        branch: str = "alert-state",
        filename: str = "state.json",
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        self.remote = remote
        self.branch = branch
        self.filename = filename
        self._sleep = sleep_fn

        self.git("init", f"--initial-branch={self.branch}")
        self.git("remote", "add", "origin", self.remote)
        self.git("config", "user.name", "github-actions[bot]")
        self.git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")

        exists = self.git("ls-remote", "--heads", "origin", f"refs/heads/{self.branch}")
        if exists.strip():
            self.git("fetch", "--depth=1", "origin", self.branch)
            self.git("checkout", "-B", self.branch, "FETCH_HEAD")

    def git(self, *args: str) -> str:
        env = os.environ.copy()
        token = env.get("GITHUB_TOKEN", "").strip()
        if token:
            auth = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
            env.update(
                GIT_CONFIG_COUNT="1",
                GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {auth}",
            )
        result = subprocess.run(
            ["git", *args],
            cwd=self.path,
            check=True,
            text=True,
            capture_output=True,
            timeout=90,
            env=env,
        )
        return result.stdout

    def load(self) -> AlertState:
        snapshot = self.path / self.filename
        if not snapshot.exists():
            return AlertState()
        return AlertState.from_dict(json.loads(snapshot.read_text(encoding="utf-8")))

    def save(self, state: AlertState) -> bool:
        snapshot = self.path / self.filename
        content = state.to_json()
        if snapshot.exists() and snapshot.read_text(encoding="utf-8") == content:
            return False

        tmp = self.path / f"{self.filename}.tmp"
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(snapshot)

        self.git("add", self.filename)
        self.git("commit", "-m", f"Checkpoint AI release alert state ({utc_now().strftime('%Y-%m-%d %H:%MZ')})")

        for attempt in range(5):
            try:
                self.git("push", "origin", f"HEAD:refs/heads/{self.branch}")
                return True
            except subprocess.SubprocessError as exc:
                detail = (getattr(exc, "stderr", None) or str(exc)).strip()
                print(f"State push attempt {attempt + 1}/5 failed: {detail}", flush=True)
                conflict = any(
                    token in detail.lower()
                    for token in ("non-fast-forward", "fetch first", "stale info")
                )
                if conflict or attempt == 4:
                    raise
                self._sleep(min(60.0, 5.0 * (2**attempt)))
        return False
