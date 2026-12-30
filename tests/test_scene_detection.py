from pathlib import Path
import subprocess

import pytest

from voxa_vision.scene_detection import detect_scene_changes


def test_detect_scene_changes_parses_sorted_timestamps(tmp_path, monkeypatch):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.scene_detection.shutil.which", lambda _: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "voxa_vision.scene_detection.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, "", "[Parsed_showinfo] n:0 pts_time:1.250\n[Parsed_showinfo] n:1 pts_time:4.500\n"
        ),
    )
    result = detect_scene_changes(media)
    assert result["status"] == "completed"
    assert [item["timestamp_seconds"] for item in result["events"]] == [1.25, 4.5]
    assert all(item["event_type"] == "candidate_scene_cut" for item in result["events"])


def test_detect_scene_changes_reports_missing_ffmpeg(tmp_path, monkeypatch):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fake")
    monkeypatch.setattr("voxa_vision.scene_detection.shutil.which", lambda _: None)
    result = detect_scene_changes(media)
    assert result["status"] == "unavailable"
    assert result["events"] == []


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1])
def test_detect_scene_changes_rejects_invalid_threshold(tmp_path, threshold):
    with pytest.raises(ValueError, match="threshold"):
        detect_scene_changes(tmp_path / "clip.mp4", threshold=threshold)
