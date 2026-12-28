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


from voxa_vision.subtitles import parse_srt


def test_parse_srt_preserves_timestamps_and_multiline_text():
    content = "\\ufeff1\\r\\n00:00:01,250 --> 00:00:02,750\\r\\nFirst line\\r\\nsecond line\\r\\n\\r\\n2\\r\\n00:00:03.000 --> 00:00:04.500\\r\\nSecond cue\\r\\n"
    segments = parse_srt(content)

    assert len(segments) == 2
    assert segments[0].cue_index == 1
    assert segments[0].start_seconds == 1.25
    assert segments[0].end_seconds == 2.75
    assert segments[0].text == "First line\\nsecond line"
    assert segments[1].start_seconds == 3.0
    assert segments[1].end_seconds == 4.5
    assert segments[1].text == "Second cue"


def test_parse_srt_skips_malformed_and_empty_cues():
    content = (
        "1\\nnot a timestamp\\nIgnored\\n\\n"
        "2\\n00:00:05,000 --> 00:00:04,000\\nReversed\\n\\n"
        "3\\n00:00:06,000 --> 00:00:07,000\\n\\n"
        "4\\n00:00:08,000 --> 00:00:09,000\\nValid cue\\n"
    )
    segments = parse_srt(content)

    assert len(segments) == 1
    assert segments[0].cue_index == 1
    assert segments[0].text == "Valid cue"
