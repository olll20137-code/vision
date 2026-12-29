from __future__ import annotations

import json

from voxa_vision import acquisition


class FakeResponse:
    def __init__(self, data: bytes, url: str, headers: dict[str, str] | None = None):
        self.data = data
        self.position = 0
        self.url = url
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self):
        return self.url

    def read(self, size: int = -1):
        if size < 0:
            size = len(self.data) - self.position
        result = self.data[self.position:self.position + size]
        self.position += len(result)
        return result


def test_commons_file_is_resolved_and_downloaded(tmp_path, monkeypatch):
    api_payload = {
        "query": {
            "pages": {
                "123": {
                    "imageinfo": [
                        {"url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.webm"}
                    ]
                }
            }
        }
    }
    responses = [
        FakeResponse(
            json.dumps(api_payload).encode(),
            "https://commons.wikimedia.org/w/api.php",
            {"Content-Length": str(len(json.dumps(api_payload)))},
        ),
        FakeResponse(
            b"fake-webm-content",
            "https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.webm",
            {"Content-Length": "17"},
        ),
    ]
    monkeypatch.setattr(acquisition, "urlopen", lambda *args, **kwargs: responses.pop(0))

    target, size = acquisition.download_commons_media(
        "https://commons.wikimedia.org/wiki/File:Example.webm",
        tmp_path / "sample.webm",
    )
    assert target.read_bytes() == b"fake-webm-content"
    assert size == 17


def test_commons_download_rejects_oversized_file(tmp_path, monkeypatch):
    api_payload = {
        "query": {
            "pages": {
                "123": {
                    "imageinfo": [
                        {"url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.webm"}
                    ]
                }
            }
        }
    }
    responses = [
        FakeResponse(json.dumps(api_payload).encode(), "https://commons.wikimedia.org/w/api.php"),
        FakeResponse(
            b"0123456789",
            "https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.webm",
            {"Content-Length": "10"},
        ),
    ]
    monkeypatch.setattr(acquisition, "urlopen", lambda *args, **kwargs: responses.pop(0))

    import pytest

    with pytest.raises(ValueError, match="exceeds"):
        acquisition.download_commons_media(
            "https://commons.wikimedia.org/wiki/File:Example.webm",
            tmp_path / "too-large.webm",
            max_bytes=5,
        )
    assert not (tmp_path / "too-large.webm").exists()


def test_direct_media_download_checks_dns_type_and_size(tmp_path, monkeypatch):
    import socket

    monkeypatch.setattr(
        acquisition.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    response = FakeResponse(
        b"valid-media-bytes",
        "https://cdn.example.net/clip.mp4",
        {"Content-Length": "17", "Content-Type": "video/mp4"},
    )

    class FakeOpener:
        def open(self, request, timeout):
            return response

    monkeypatch.setattr(acquisition, "build_opener", lambda *args: FakeOpener())
    target, size = acquisition.download_direct_media(
        "https://cdn.example.net/clip.mp4", tmp_path / "clip.mp4"
    )
    assert target.read_bytes() == b"valid-media-bytes"
    assert size == 17


def test_direct_media_download_rejects_private_dns(tmp_path, monkeypatch):
    import socket
    import pytest

    monkeypatch.setattr(
        acquisition.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))
        ],
    )
    with pytest.raises(ValueError, match="private or non-public"):
        acquisition.download_direct_media(
            "https://cdn.example.net/clip.mp4", tmp_path / "clip.mp4"
        )
    assert not (tmp_path / "clip.mp4").exists()


def test_direct_media_download_rejects_non_media_content_type(tmp_path, monkeypatch):
    import socket
    import pytest

    monkeypatch.setattr(
        acquisition.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    response = FakeResponse(
        b"not media",
        "https://cdn.example.net/clip.mp4",
        {"Content-Type": "text/html"},
    )

    class FakeOpener:
        def open(self, request, timeout):
            return response

    monkeypatch.setattr(acquisition, "build_opener", lambda *args: FakeOpener())
    with pytest.raises(ValueError, match="not a supported media"):
        acquisition.download_direct_media(
            "https://cdn.example.net/clip.mp4", tmp_path / "clip.mp4"
        )
    assert not (tmp_path / "clip.mp4").exists()


def test_direct_media_download_removes_partial_file_on_stream_overflow(tmp_path, monkeypatch):
    import socket
    import pytest

    monkeypatch.setattr(
        acquisition.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    response = FakeResponse(
        b"0123456789",
        "https://cdn.example.net/clip.mp4",
        {"Content-Type": "video/mp4"},
    )

    class FakeOpener:
        def open(self, request, timeout):
            return response

    monkeypatch.setattr(acquisition, "build_opener", lambda *args: FakeOpener())
    target = tmp_path / "too-large.mp4"
    with pytest.raises(ValueError, match="exceeds"):
        acquisition.download_direct_media(
            "https://cdn.example.net/clip.mp4", target, max_bytes=5
        )
    assert not target.exists()


def test_redirect_handler_rejects_private_destination(monkeypatch):
    import socket
    import pytest

    monkeypatch.setattr(
        acquisition.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", 443))
        ],
    )
    handler = acquisition._PublicHttpsRedirectHandler()
    with pytest.raises(ValueError, match="private or non-public"):
        handler.redirect_request(
            None,
            None,
            302,
            "Found",
            {},
            "https://internal.example/secret.mp4",
        )
