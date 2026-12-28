import subprocess

from voxa_vision.media_probe import MediaInfo, MediaStream
from voxa_vision.subtitles import extract_subtitle_tracks


def test_extracts_text_subtitle_and_reports_unsupported_codec(tmp_path, monkeypatch):
    media = tmp_path / "sample.mkv"
    media.write_bytes(b"fake media")
    monkeypatch.setattr("voxa_vision.subtitles.shutil.which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "voxa_vision.subtitles.inspect_media_file",
        lambda *args, **kwargs: MediaInfo(
            path=str(media), duration_seconds=8.0, format_name="matroska",
            size_bytes=10,
            streams=(
                MediaStream(0, "video", "h264"),
                MediaStream(1, "subtitle", "ass", tags={"language": "en", "title": "English"}),
                MediaStream(2, "subtitle", "hdmv_pgs_subtitle", tags={"language": "ja"}),
            ),
        ),
    )

    def fake_run(command, **kwargs):
        target = command[-1]
        with open(target, "w", encoding="utf-8") as stream:
            stream.write("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.subtitles.subprocess.run", fake_run)
    tracks = extract_subtitle_tracks(media, tmp_path / "out")

    assert len(tracks) == 2
    assert tracks[0].status == "extracted"
    assert tracks[0].language == "en"
    assert tracks[0].title == "English"
    assert tracks[0].format == "srt"
    assert "Hello" in open(tracks[0].path, encoding="utf-8").read()
    assert tracks[1].status == "unsupported_codec"
    assert tracks[1].language == "ja"


def test_no_subtitle_streams_returns_empty_tuple(tmp_path, monkeypatch):
    media = tmp_path / "sample.mp4"
    media.write_bytes(b"fake media")
    monkeypatch.setattr("voxa_vision.subtitles.shutil.which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "voxa_vision.subtitles.inspect_media_file",
        lambda *args, **kwargs: MediaInfo(
            path=str(media), duration_seconds=1.0, format_name="mov",
            size_bytes=10, streams=(MediaStream(0, "video", "h264"),),
        ),
    )
    assert extract_subtitle_tracks(media, tmp_path / "out") == ()
