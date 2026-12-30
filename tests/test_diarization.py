from pathlib import Path
from unittest.mock import Mock

from voxa_vision.diarization import diarize_audio, parse_rttm


def test_parse_rttm_sorts_turns_and_converts_duration():
    parsed = parse_rttm(
        "SPEAKER rec 1 2.50 1.25 <NA> <NA> speaker_2 <NA> <NA>\n"
        "SPEAKER rec 1 0.00 0.80 <NA> <NA> speaker_1 <NA> <NA>\n"
    )
    assert [(x.start_seconds, x.end_seconds, x.speaker_id) for x in parsed] == [
        (0.0, 0.8, "speaker_1"),
        (2.5, 3.75, "speaker_2"),
    ]


def test_parse_rttm_skips_non_speaker_records():
    assert parse_rttm(";;NA\n") == ()


def test_parse_rttm_rejects_malformed_speaker_record():
    try:
        parse_rttm("SPEAKER too short")
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("Expected malformed RTTM to fail")


def test_diarization_reports_missing_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr("voxa_vision.diarization.shutil.which", lambda _: None)
    result = diarize_audio(tmp_path / "audio.wav", tmp_path)
    assert result.status == "unavailable"
    assert result.turns == ()


def test_diarization_runs_cli_and_reads_rttm(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")
    monkeypatch.setattr("voxa_vision.diarization.shutil.which", lambda _: "/usr/bin/nemo-speech")

    def fake_run(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            "SPEAKER rec 1 0.20 1.00 <NA> <NA> speaker_1 <NA> <NA>\n",
            encoding="utf-8",
        )
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("voxa_vision.diarization.subprocess.run", fake_run)
    result = diarize_audio(audio, tmp_path / "out")
    assert result.status == "completed"
    assert result.backend == "nemo_speech_cpp"
    assert result.turns[0].speaker_id == "speaker_1"
    assert result.turns[0].end_seconds == 1.2


def test_diarization_reports_runtime_failure(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")
    monkeypatch.setattr("voxa_vision.diarization.shutil.which", lambda _: "/usr/bin/nemo-speech")
    monkeypatch.setattr(
        "voxa_vision.diarization.subprocess.run",
        lambda *a, **k: Mock(returncode=2, stdout="", stderr="model load failed"),
    )
    result = diarize_audio(audio, tmp_path / "out")
    assert result.status == "failed"
    assert result.error == "Diarization runtime exited with code 2."
