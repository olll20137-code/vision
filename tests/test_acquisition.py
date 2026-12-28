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
