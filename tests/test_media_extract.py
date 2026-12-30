from pathlib import Path
import subprocess

import pytest

from voxa_vision.media_extract import MediaExtractionError, extract_media
from voxa_vision.media_probe import MediaInfo, MediaStream


def _fake_info(path, **kwargs):
    return MediaInfo(
        path=str(path),
        duration_seconds=21.0,
        format_name="mov,mp4",
        size_bytes=100,
        streams=(
            MediaStream(0, "video", "h264", width=640, height=360),
            MediaStream(1, "audio", "aac", sample_rate=48000, channels=2),
        ),
    )


def test_extract_media_creates_sampled_frames_and_audio(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    output = tmp_path / "out"

    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voxa_vision.media_extract.inspect_media_file", _fake_info)

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(source, output, frame_interval_seconds=10)

    assert [frame.timestamp_seconds for frame in result.frames] == [0.0, 10.0, 20.0]
    assert all((output / Path(frame.path).name).is_file() for frame in result.frames)
    assert result.audio_path is not None
    assert result.duration_seconds == 21.0
    assert (output / "audio_mono_16khz.wav").is_file()


def test_extract_media_enforces_frame_limit(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voxa_vision.media_extract.inspect_media_file", _fake_info)

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(source, tmp_path / "out", frame_interval_seconds=1, max_frames=2,
                           extract_audio=False)
    assert len(result.frames) == 2


def test_extract_media_rejects_invalid_interval(tmp_path):
    with pytest.raises(MediaExtractionError, match="greater than zero"):
        extract_media(tmp_path / "source.mp4", tmp_path / "out", frame_interval_seconds=0)


def test_extract_media_rejects_missing_ffmpeg(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda _: None)
    with pytest.raises(MediaExtractionError, match="ffmpeg and ffprobe"):
        extract_media(source, tmp_path / "out")



def test_extract_media_prioritizes_frames_around_scene_cuts(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    output = tmp_path / "out"
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voxa_vision.media_extract.inspect_media_file", _fake_info)

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, output, frame_interval_seconds=10, max_frames=5,
        extract_audio=False, extract_subtitles=False,
        scene_change_timestamps=[5.0],
    )
    timestamps = [frame.timestamp_seconds for frame in result.frames]
    assert timestamps == [0.0, 4.5, 5.5, 9.975, 19.95]
    assert len(timestamps) <= 5



def test_extract_media_keeps_baseline_across_clip_with_many_scene_cuts(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voxa_vision.media_extract.inspect_media_file", _fake_info)

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, tmp_path / "out", frame_interval_seconds=10, max_frames=6,
        extract_audio=False, extract_subtitles=False,
        scene_change_timestamps=[2.0, 5.0, 8.0, 12.0, 18.0],
    )
    timestamps = [frame.timestamp_seconds for frame in result.frames]
    assert len(timestamps) <= 6
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == 0.0
    assert timestamps[-1] > 19.5


def test_extract_media_retries_frame_with_accurate_seek(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    output = tmp_path / "out"
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voxa_vision.media_extract.inspect_media_file", _fake_info)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        # Simulate a successful fast-seek process that produces no frame.
        if "-ss" in command and command.index("-ss") > command.index("-i"):
            with open(command[-1], "wb") as stream:
                stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, output, frame_interval_seconds=10, max_frames=1,
        extract_audio=False, extract_subtitles=False,
    )

    assert len(result.frames) == 1
    assert len(calls) == 2
    assert calls[0].index("-ss") < calls[0].index("-i")
    assert calls[1].index("-ss") > calls[1].index("-i")
    assert Path(result.frames[0].path).is_file()




def test_extract_media_filters_scene_candidates_past_video_stream_duration(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "voxa_vision.media_extract.inspect_media_file",
        lambda path, **kwargs: MediaInfo(
            path=str(path), duration_seconds=30.0, format_name="mov,mp4",
            size_bytes=100,
            streams=(
                MediaStream(0, "video", "h264", width=640, height=360, duration_seconds=25.0),
                MediaStream(1, "audio", "aac", sample_rate=48000, channels=2,
                            duration_seconds=30.0),
            ),
        ),
    )

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, tmp_path / "out", max_frames=6,
        extract_audio=False, extract_subtitles=False,
        scene_change_timestamps=[24.8],
    )

    timestamps = [frame.timestamp_seconds for frame in result.frames]
    assert timestamps
    assert all(timestamp < 25.0 for timestamp in timestamps)

def test_extract_media_does_not_seek_past_video_stream_duration(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "voxa_vision.media_extract.inspect_media_file",
        lambda path, **kwargs: MediaInfo(
            path=str(path), duration_seconds=30.0, format_name="mov,mp4",
            size_bytes=100,
            streams=(
                MediaStream(0, "video", "h264", width=640, height=360, duration_seconds=25.0),
                MediaStream(1, "audio", "aac", sample_rate=48000, channels=2,
                            duration_seconds=30.0),
            ),
        ),
    )

    def fake_run(command, **kwargs):
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, tmp_path / "out", frame_interval_seconds=10,
        extract_audio=False, extract_subtitles=False,
    )

    assert [frame.timestamp_seconds for frame in result.frames] == [0.0, 10.0, 20.0]
    assert result.duration_seconds == 30.0

def test_extract_media_does_not_seek_at_video_stream_end(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.media_extract.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "voxa_vision.media_extract.inspect_media_file",
        lambda path, **kwargs: MediaInfo(
            path=str(path), duration_seconds=27.233, format_name="mov,mp4",
            size_bytes=100,
            streams=(MediaStream(0, "video", "h264", width=640, height=360,
                                 duration_seconds=27.233),),
        ),
    )
    timestamps_seen = []

    def fake_run(command, **kwargs):
        if "-ss" in command:
            timestamps_seen.append(float(command[command.index("-ss") + 1]))
        with open(command[-1], "wb") as stream:
            stream.write(b"generated")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("voxa_vision.media_extract.subprocess.run", fake_run)
    result = extract_media(
        source, tmp_path / "out", max_frames=6,
        extract_audio=False, extract_subtitles=False,
    )

    assert result.frames
    assert max(timestamps_seen) <= 26.733
    assert all(frame.timestamp_seconds <= 26.733 for frame in result.frames)

