from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Mapping

import requests

try:
    from curl_cffi import requests as cffi_requests
except ImportError:  # pragma: no cover - optional fallback in minimal envs
    cffi_requests = None


DEFAULT_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_CF_CHALLENGE_MARKERS = (
    "<title>just a moment...</title>",
    "attention required! | cloudflare",
    "/cdn-cgi/challenge-platform",
    "cf-browser-verification",
    "enable javascript and cookies to continue",
)


class HttpFetchError(RuntimeError):
    """Raised when all HTTP fetch strategies fail for a URL."""

    def __init__(self, message: str, *, status_code: int | None = None, is_challenge: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.is_challenge = is_challenge


@dataclass(slots=True)
class HttpResponse:
    url: str
    status_code: int
    text: str
    headers: dict[str, str]
    backend: str


def is_cloudflare_challenge(status_code: int, headers: Mapping[str, str], text: str) -> bool:
    """Detect Cloudflare interstitial/WAF challenge pages even when HTTP 200 or 403."""
    lower_headers = {k.lower(): str(v).lower() for k, v in headers.items()}
    if "cf-mitigated" in lower_headers:
        return True
    sample = text[:25_000].lower()
    if status_code in (403, 503) and any(marker in sample for marker in _CF_CHALLENGE_MARKERS):
        return True
    if status_code == 200 and len(text) < 25_000 and any(marker in sample for marker in _CF_CHALLENGE_MARKERS):
        return True
    return False


class ResilientHttpClient:
    """Tiered HTTP fetcher using curl_cffi browser impersonation + requests fallback."""

    def __init__(
        self,
        *,
        timeout: int = 25,
        retry_delays: tuple[float, ...] = (1.5, 4.0),
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.timeout = timeout
        self.retry_delays = retry_delays
        self._sleep = sleep_fn
        self._requests_session = requests.Session()
        self._requests_session.headers.update(DEFAULT_BROWSER_HEADERS)

    def _strategies(self) -> list[tuple[str, Callable[[str, dict[str, str]], HttpResponse]]]:
        strategies: list[tuple[str, Callable[[str, dict[str, str]], HttpResponse]]] = []
        if cffi_requests is not None:
            strategies.append(("curl_cffi:chrome", self._make_cffi_fetcher("chrome")))
            strategies.append(("curl_cffi:safari", self._make_cffi_fetcher("safari17_0")))
        strategies.append(("requests", self._fetch_requests))
        return strategies

    def _make_cffi_fetcher(self, impersonate: str) -> Callable[[str, dict[str, str]], HttpResponse]:
        def _fetch(url: str, extra_headers: dict[str, str]) -> HttpResponse:
            assert cffi_requests is not None
            headers = {"Accept-Language": "en-US,en;q=0.9", **extra_headers}
            resp = cffi_requests.get(
                url,
                impersonate=impersonate,
                headers=headers,
                timeout=self.timeout,
                allow_redirects=True,
            )
            return HttpResponse(
                url=str(resp.url),
                status_code=int(resp.status_code),
                text=resp.text,
                headers={str(k): str(v) for k, v in resp.headers.items()},
                backend=f"curl_cffi:{impersonate}",
            )

        return _fetch

    def _fetch_requests(self, url: str, extra_headers: dict[str, str]) -> HttpResponse:
        resp = self._requests_session.get(
            url,
            headers=extra_headers or None,
            timeout=self.timeout,
            allow_redirects=True,
        )
        return HttpResponse(
            url=str(resp.url),
            status_code=int(resp.status_code),
            text=resp.text,
            headers={str(k): str(v) for k, v in resp.headers.items()},
            backend="requests",
        )

    def get(self, url: str, *, accept: str | None = None) -> HttpResponse:
        extra_headers: dict[str, str] = {}
        if accept:
            extra_headers["Accept"] = accept

        strategies = self._strategies()
        last_error: str = "no strategies attempted"
        last_status: int | None = None
        last_challenge = False

        for idx, (name, fetch_fn) in enumerate(strategies):
            try:
                response = fetch_fn(url, extra_headers)
                if is_cloudflare_challenge(response.status_code, response.headers, response.text):
                    last_status = response.status_code
                    last_challenge = True
                    last_error = f"{name}: Cloudflare challenge (HTTP {response.status_code})"
                elif response.status_code >= 400:
                    last_status = response.status_code
                    last_challenge = False
                    last_error = f"{name}: HTTP {response.status_code}"
                    # Non-retriable 404/410 should fail fast rather than hammering.
                    if response.status_code in (404, 410):
                        raise HttpFetchError(
                            f"GET {url} failed: {last_error}",
                            status_code=last_status,
                            is_challenge=False,
                        )
                elif not response.text or not response.text.strip():
                    last_status = response.status_code
                    last_challenge = False
                    last_error = f"{name}: empty response body (HTTP {response.status_code})"
                else:
                    return response
            except HttpFetchError:
                raise
            except Exception as exc:
                last_error = f"{name}: {exc}"
                last_status = None
                last_challenge = False

            if idx < len(strategies) - 1:
                delay = self.retry_delays[min(idx, len(self.retry_delays) - 1)] if self.retry_delays else 0.0
                if delay > 0:
                    self._sleep(delay)

        raise HttpFetchError(
            f"GET {url} failed after {len(strategies)} attempts: {last_error}",
            status_code=last_status,
            is_challenge=last_challenge,
        )
