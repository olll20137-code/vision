from voxa_vision.evidence_timeline import build_evidence_timeline


def test_build_evidence_timeline_keeps_modalities_separate_and_sorts_by_time():
    analysis = {
        "transcript": {
            "language": "en",
            "segments": [{"start_seconds": 1.0, "end_seconds": 2.0, "text": "Hello"}],
        },
        "speaker_attributions": [{"status": "assigned", "speaker_id": "speaker_1"}],
        "subtitle_tracks": [{
            "stream_index": 3, "language": "en",
            "segments": [{"cue_index": 1, "start_seconds": 1.1, "end_seconds": 1.9, "text": "Hello!"}],
        }],
        "diarization": {
            "backend": "test",
            "turns": [{"start_seconds": 0.9, "end_seconds": 2.1, "speaker_id": "speaker_1"}],
        },
        "visual_analysis": {
            "model": "florence-test",
            "frame_results": [{
                "timestamp_seconds": 1.0, "image_path": "frame.jpg",
                "status": "completed", "caption": "A person standing.",
                "objects": [{"label": "person", "bbox_xyxy": [1, 2, 3, 4]}],
            }],
        },
        "acoustic_features": {
            "silence_threshold_dbfs": -40.0,
            "pauses": [{"start_seconds": 2.2, "end_seconds": 2.6, "duration_seconds": 0.4}],
        },
        "prosody_features": {
            "pitch_track": [{"timestamp_seconds": 0.5, "f0_hz": 180.0, "periodicity": 0.9}],
        },
        "screen_text_ocr": {"backend": "tesseract", "languages": ["eng"], "frame_results": [{"frame_index": 0, "timestamp_seconds": 1.0, "status": "completed", "text": "SALE 50%", "mean_confidence": 88.0}]},
        "scene_detection": {
            "backend": "ffmpeg_scene_filter",
            "events": [{"timestamp_seconds": 3.2, "event_type": "candidate_scene_cut"}],
        },
    }
    timeline = build_evidence_timeline(analysis)
    assert [item["timestamp_seconds"] for item in timeline] == sorted(
        item["timestamp_seconds"] for item in timeline
    )
    assert {item["evidence_type"] for item in timeline} == {
        "asr_segment", "embedded_subtitle", "diarization_turn",
        "frame_caption", "frame_object_detection",
        "low_energy_interval", "fundamental_frequency", "candidate_scene_cut",
        "on_screen_text_ocr",
    }
    asr = next(item for item in timeline if item["evidence_type"] == "asr_segment")
    assert asr["content"]["speaker_attribution"]["speaker_id"] == "speaker_1"
    visual = next(item for item in timeline if item["evidence_type"] == "frame_caption")
    assert visual["modality"] == "video"
    assert visual["timestamp_seconds"] == 1.0
    ocr = next(item for item in timeline if item["evidence_type"] == "on_screen_text_ocr")
    assert ocr["modality"] == "text"
    assert ocr["content"]["text"] == "SALE 50%"
    assert ocr["source"]["backend"] == "tesseract"


def test_build_evidence_timeline_skips_invalid_timestamps():
    assert build_evidence_timeline({
        "transcript": {"segments": [{"start_seconds": "bad", "end_seconds": 2, "text": "x"}]}
    }) == []
