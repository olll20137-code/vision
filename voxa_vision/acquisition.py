"""Authorized public-media acquisition from Wikimedia Commons."""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote, unquote, urlencode, urlparse
from urllib.request import Request, urlopen


COMMONS_HOST = "commons.wikimedia.org"
UPLOAD_HOST = "upload.wikimedia.org"
USER_AGENT = "VoxaVision/0.1 (public-media research; contact: project maintainer)"
DEFAULT_MAX_BYTES = 500 * 1024 * 1024


def _commons_title(page_url: str) -> str:
    parsed = urlparse(page_url)
    if parsed.scheme != "https" or parsed.hostname != COMMONS_HOST:
        raise ValueError("Only HTTPS Wikimedia Commons file pages are supported.")
    if not parsed.path.startswith("/wiki/File:"):
        raise ValueError("URL must point to a Wikimedia Commons File: page.")
    title = unquote(parsed.path.removeprefix("/wiki/"))
    if not title.startswith("File:") or len(title) > 500:
        raise ValueError("Invalid Wikimedia Commons file title.")
    return title


def resolve_commons_file_url(page_url: str, *, timeout: float = 20.0) -> str:
    """Resolve a Commons file page through the official MediaWiki API."""
    title = _commons_title(page_url)
    query = urlencode({
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url",
        "titles": title,
    })
    endpoint = f"https://{COMMONS_HOST}/w/api.php?{query}"
    request = Request(endpoint, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            if urlparse(response.geturl()).hostname != COMMONS_HOST:
                raise ValueError("Unexpected host while resolving Commons metadata.")
            payload = json.loads(response.read(2 * 1024 * 1024))
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Wikimedia Commons API request failed: {exc}") from exc

    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        imageinfo = page.get("imageinfo") or []
        if imageinfo:
            media_url = imageinfo[0].get("url", "")
            parsed = urlparse(media_url)
            if parsed.scheme == "https" and parsed.hostname == UPLOAD_HOST:
                return media_url
    raise ValueError("The Commons API did not return a downloadable public media file.")


def download_commons_media(
    page_url: str,
    destination: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout: float = 30.0,
) -> tuple[Path, int]:
    """Download the public file returned by Commons, with host and size checks."""
    media_url = resolve_commons_file_url(page_url, timeout=timeout)
    parsed = urlparse(media_url)
    if parsed.scheme != "https" or parsed.hostname != UPLOAD_HOST:
        raise ValueError("Resolved media URL is outside the Wikimedia upload host.")

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(media_url, headers={"User-Agent": USER_AGENT})
    total = 0
    try:
        with urlopen(request, timeout=timeout) as response:
            final = urlparse(response.geturl())
            if final.scheme != "https" or final.hostname != UPLOAD_HOST:
                raise ValueError("Media download redirected outside Wikimedia uploads.")
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise ValueError("Wikimedia media file exceeds the configured size limit.")
            with target.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError("Wikimedia media file exceeds the configured size limit.")
                    output.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if total == 0:
        target.unlink(missing_ok=True)
        raise ValueError("Wikimedia returned an empty media file.")
    return target, total
