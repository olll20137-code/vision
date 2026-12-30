import json
import subprocess

import pytest

from voxa_vision.media_probe import MediaProbeError, inspect_media_file


def test_inspect_media_file_returns_stream_metadata(tmp_path, monkeypatch):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"fake-media")
    monkeypatch.setattr("voxa_vision.media_probe.shutil.which", lambda _: "/usr/bin/ffprobe")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 0,
            stdout=json.dumps({
                "format": {"duration": "12.5", "format_name": "mov,mp4"},
                "streams": [
                    {"index": 0, "codec_type": "video", "codec_name": "h264",
                     "width": 1280, "height": 720, "duration": "10.5"},
                    {"index": 1, "codec_type": "audio", "codec_name": "aac",
                     "sample_rate": "48000", "channels": 2},
                    {"index": 2, "codec_type": "subtitle", "codec_name": "subrip",
                     "tags": {"language": "ru", "title": "Russian captions"}},
                ],
            }), stderr="",
        )

    monkeypatch.setattr("voxa_vision.media_probe.subprocess.run", fake_run)
    result = inspect_media_file(media)

    assert result.duration_seconds == 12.5
    assert result.format_name == "mov,mp4"
    assert result.streams[0].width == 1280
    assert result.streams[0].duration_seconds == 10.5
    assert result.streams[1].sample_rate == 48000
    assert result.streams[2].tags == {"language": "ru", "title": "Russian captions"}


def test_inspect_media_file_rejects_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr("voxa_vision.media_probe.shutil.which", lambda _: "/usr/bin/ffprobe")
    with pytest.raises(MediaProbeError, match="not accessible"):
        inspect_media_file(tmp_path / "missing.mp4")


def test_inspect_media_file_rejects_empty_file(tmp_path, monkeypatch):
    media = tmp_path / "empty.mp4"
    media.write_bytes(b"")
    monkeypatch.setattr("voxa_vision.media_probe.shutil.which", lambda _: "/usr/bin/ffprobe")
    with pytest.raises(MediaProbeError, match="empty"):
        inspect_media_file(media)


def test_inspect_media_file_requires_ffprobe(tmp_path, monkeypatch):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"fake-media")
    monkeypatch.setattr("voxa_vision.media_probe.shutil.which", lambda _: None)
    with pytest.raises(MediaProbeError, match="ffprobe is not installed"):
        inspect_media_file(media)
