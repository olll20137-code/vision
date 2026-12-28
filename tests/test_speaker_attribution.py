from voxa_vision.speaker_attribution import attribute_speakers


def test_assigns_asr_segment_to_speaker_by_time_overlap():
    segments = [
        {"start_seconds": 0.0, "end_seconds": 2.0, "text": "Hello"},
        {"start_seconds": 2.0, "end_seconds": 4.0, "text": "Hi"},
    ]
    turns = [
        {"start_seconds": 0.0, "end_seconds": 2.0, "speaker_id": "speaker_1"},
        {"start_seconds": 2.0, "end_seconds": 4.0, "speaker_id": "speaker_2"},
    ]
    result = attribute_speakers(segments, turns)
    assert [item.status for item in result] == ["assigned", "assigned"]
    assert [item.speaker_id for item in result] == ["speaker_1", "speaker_2"]
    assert result[0].coverage == 1.0


def test_keeps_overlapping_speakers_ambiguous():
    segments = [{"start_seconds": 0.0, "end_seconds": 2.0, "text": "Overlap"}]
    turns = [
        {"start_seconds": 0.0, "end_seconds": 1.4, "speaker_id": "speaker_1"},
        {"start_seconds": 0.6, "end_seconds": 2.0, "speaker_id": "speaker_2"},
    ]
    result = attribute_speakers(segments, turns)[0]
    assert result.status == "ambiguous"
    assert result.speaker_id is None
    assert set(result.competing_speakers) == {"speaker_1", "speaker_2"}


def test_reports_missing_and_invalid_timing_without_guessing():
    segments = [
        {"start_seconds": 0.0, "end_seconds": 1.0, "text": "No match"},
        {"start_seconds": 2.0, "end_seconds": 2.0, "text": "Invalid"},
    ]
    result = attribute_speakers(segments, [])
    assert result[0].status == "no_reliable_overlap"
    assert result[1].status == "invalid_segment"


def test_rejects_invalid_thresholds():
    try:
        attribute_speakers([], [], min_coverage=1.1)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid threshold must be rejected")


def test_overlapping_turns_for_same_speaker_are_not_double_counted():
    segments = [{"start_seconds": 0.0, "end_seconds": 2.0, "text": "Hello"}]
    turns = [
        {"start_seconds": 0.0, "end_seconds": 1.5, "speaker_id": "speaker_1"},
        {"start_seconds": 0.5, "end_seconds": 2.0, "speaker_id": "speaker_1"},
    ]
    result = attribute_speakers(segments, turns)[0]
    assert result.status == "assigned"
    assert result.speaker_id == "speaker_1"
    assert result.coverage == 1.0
