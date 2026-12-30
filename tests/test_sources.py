import pytest

from voxa_vision.sources import assess_video_url


@pytest.mark.parametrize(
    ("url", "platform"),
    [
        ("https://commons.wikimedia.org/wiki/File:Example_video.webm", "wikimedia_commons"),
        ("https://www.youtube.com/watch?v=abc123", "youtube"),
        ("https://youtu.be/abc123", "youtube"),
        ("https://www.tiktok.com/@creator/video/123", "tiktok"),
        ("https://www.instagram.com/reel/abc/", "instagram"),
        ("https://x.com/user/status/123", "x"),
        ("https://www.twitch.tv/videos/123", "twitch"),
        ("https://cdn.example.net/media/clip.mp4?token=abc", "direct_media"),
    ],
)
def test_supported_platforms_are_classified(url: str, platform: str) -> None:
    result = assess_video_url(url)
    assert result.platform == platform
    assert result.media_accessible is False


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/admin",
        "http://localhost/video",
        "https://example.com/video",
        "http://cdn.example.net/media/clip.mp4",
        "https://cdn.example.net/media/clip.txt",
        "https://commons.wikimedia.org/wiki/Main_Page",
        "https://user:pass@youtube.com/watch?v=abc",
    ],
)
def test_unsafe_or_unsupported_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        assess_video_url(url)

@pytest.mark.parametrize(
    "url",
    [
        "http://commons.wikimedia.org/wiki/File:Example.webm",
        "https://subdomain.commons.wikimedia.org/wiki/File:Example.webm",
        "https://commons.wikimedia.org/wiki/Category:Videos",
    ],
)
def test_commons_requires_official_https_file_page(url: str) -> None:
    with pytest.raises(ValueError):
        assess_video_url(url)
