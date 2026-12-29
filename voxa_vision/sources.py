"""Source URL validation and capability classification.

This module deliberately does not fetch remote pages or media. A URL is not
sufficient authorization or evidence that a platform exposes media bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlparse
from pathlib import PurePosixPath


@dataclass(frozen=True)
class SourceAssessment:
    platform: str
    normalized_url: str
    access_mode: str
    media_accessible: bool
    explanation: str


_DIRECT_MEDIA_SUFFIXES = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".mpg", ".mpeg", ".ts", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac"}


_HOSTS: dict[str, tuple[str, str, str]] = {
    "commons.wikimedia.org": (
        "wikimedia_commons",
        "wikimedia_commons_api",
        "A Wikimedia Commons file page was recognized. Voxa can resolve public file "
        "metadata through the Commons API and retrieve the listed media file.",
    ),
    "youtube.com": (
        "youtube",
        "platform_api_or_authorized_media",
        "A YouTube URL was recognized. Public URL access does not itself grant "
        "audio/video or caption access; an authorized acquisition path is required.",
    ),
    "youtu.be": (
        "youtube",
        "platform_api_or_authorized_media",
        "A YouTube short URL was recognized. An authorized media or caption path "
        "must be verified before analysis.",
    ),
    "tiktok.com": (
        "tiktok",
        "platform_api_or_user_provided_media",
        "A TikTok URL was recognized. Access depends on platform permissions and "
        "whether the media is lawfully available to this service.",
    ),
    "instagram.com": (
        "instagram",
        "platform_api_or_user_provided_media",
        "An Instagram URL was recognized. Access depends on authorization and "
        "platform restrictions; no media has been retrieved.",
    ),
    "x.com": (
        "x",
        "platform_api_or_user_provided_media",
        "An X URL was recognized. Media access requires a permitted source.",
    ),
    "twitter.com": (
        "x",
        "platform_api_or_user_provided_media",
        "A Twitter/X URL was recognized. Media access requires a permitted source.",
    ),
    "twitch.tv": (
        "twitch",
        "platform_api_or_authorized_media",
        "A Twitch URL was recognized. A permitted API or authorized media source "
        "must be verified before analysis.",
    ),
}


def _is_public_ip(host: str) -> bool:
    try:
        address = ip_address(host)
    except ValueError:
        return True  # DNS names are checked by allow-list below.
    return address.is_global


def assess_video_url(raw_url: str) -> SourceAssessment:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("URL must use http or https.")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL must contain a valid public hostname and no credentials.")
    host = parsed.hostname.lower().rstrip(".")
    if not _is_public_ip(host):
        raise ValueError("Private or non-public IP addresses are not accepted.")

    match = None
    for domain, details in _HOSTS.items():
        if host == domain or host.endswith("." + domain):
            match = details
            break
    if match is None:
        suffix = PurePosixPath(parsed.path.lower()).suffix
        if parsed.scheme == "https" and suffix in _DIRECT_MEDIA_SUFFIXES:
            return SourceAssessment(
                platform="direct_media",
                normalized_url=parsed._replace(fragment="").geturl(),
                access_mode="direct_https_media_url",
                media_accessible=False,
                explanation=(
                    "The HTTPS URL has a recognized media-file extension. Voxa will "
                    "verify DNS targets, redirects, response type, and byte limits "
                    "during retrieval; the media is not yet confirmed accessible."
                ),
            )
        raise ValueError(
            "Unsupported video platform or media URL. Direct media URLs must use HTTPS "
            "and a recognized audio/video file extension."
        )

    platform, access_mode, explanation = match
    if platform == "wikimedia_commons":
        if host != "commons.wikimedia.org" or parsed.scheme != "https":
            raise ValueError("Wikimedia Commons acquisition requires its official HTTPS host.")
        if not parsed.path.startswith("/wiki/File:"):
            raise ValueError("Wikimedia Commons URL must point to a File: page.")
    normalized = parsed._replace(fragment="").geturl()
    return SourceAssessment(
        platform=platform,
        normalized_url=normalized,
        access_mode=access_mode,
        media_accessible=False,
        explanation=explanation,
    )
