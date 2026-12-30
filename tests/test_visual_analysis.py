from voxa_vision.visual_analysis import analyze_frames


def test_visual_analysis_is_not_started_without_explicit_model(monkeypatch):
    monkeypatch.delenv("VOXA_VISION_MODEL", raising=False)
    result = analyze_frames([])
    assert result.status == "not_started"
    assert result.backend == "florence2"
    assert result.frames_analyzed == 0
    assert "explicitly enable" in result.error


def test_visual_analysis_reports_no_frames_even_when_model_is_configured(monkeypatch):
    monkeypatch.setenv("VOXA_VISION_MODEL", "microsoft/Florence-2-base-ft")
    result = analyze_frames([])
    assert result.status == "not_started"
    assert result.model == "microsoft/Florence-2-base-ft"
    assert "No extracted frames" in result.error

def test_visual_analysis_rejects_unapproved_remote_code_model(monkeypatch):
    monkeypatch.setenv("VOXA_VISION_MODEL", "someone/unknown-model")
    result = analyze_frames([{"timestamp_seconds": 0.0, "path": "unused.jpg"}])
    assert result.status == "failed"
    assert result.frames_analyzed == 0
    assert "Unapproved model ID" in result.error
