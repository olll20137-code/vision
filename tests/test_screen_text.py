from types import SimpleNamespace
import sys

from voxa_vision.screen_text import extract_screen_text


def test_screen_text_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VOXA_OCR_LANGUAGES", raising=False)
    result = extract_screen_text([{"timestamp_seconds": 1.0, "path": "frame.jpg"}])
    assert result["status"] == "not_started"
    assert result["frame_results"] == []


def test_screen_text_rejects_unknown_language(monkeypatch):
    monkeypatch.setenv("VOXA_OCR_LANGUAGES", "eng+xyz")
    result = extract_screen_text([])
    assert result["status"] == "failed"
    assert "allowed values" in result["error"]


def test_screen_text_records_timestamp_and_recognized_text(monkeypatch):
    monkeypatch.setenv("VOXA_OCR_LANGUAGES", "eng+rus")

    class FakeImage:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_pil = SimpleNamespace(Image=SimpleNamespace(open=lambda path: FakeImage()))
    fake_tesseract = SimpleNamespace(
        Output=SimpleNamespace(DICT="dict"),
        image_to_string=lambda image, lang: "SALE 50%",
        image_to_data=lambda image, lang, output_type: {"conf": ["90", "80", "-1"]},
    )
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tesseract)

    result = extract_screen_text([
        SimpleNamespace(timestamp_seconds=12.5, path="frame.jpg")
    ])

    assert result["status"] == "completed"
    assert result["languages"] == ["eng", "rus"]
    assert result["frame_results"][0]["timestamp_seconds"] == 12.5
    assert result["frame_results"][0]["text"] == "SALE 50%"
    assert result["frame_results"][0]["mean_confidence"] == 85.0


def test_screen_text_reports_no_frames_without_loading_dependencies(monkeypatch):
    monkeypatch.setenv("VOXA_OCR_LANGUAGES", "eng")
    result = extract_screen_text([])
    assert result["status"] == "not_started"
    assert "No sampled frames" in result["error"]
