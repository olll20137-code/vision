from voxa_vision.subtitle_compare import compare_subtitle_segments


def test_compares_matching_and_different_text_by_timestamp_overlap():
    subtitles = [
        {"cue_index": 1, "start_seconds": 0.0, "end_seconds": 1.0, "text": "Hello, world!"},
        {"cue_index": 2, "start_seconds": 2.0, "end_seconds": 3.0, "text": "Good morning."},
    ]
    asr = [
        {"start_seconds": 0.1, "end_seconds": 0.8, "text": "Hello world."},
        {"start_seconds": 2.1, "end_seconds": 2.9, "text": "Good evening."},
    ]

    results = compare_subtitle_segments(subtitles, asr, subtitle_language="en", asr_language="en")

    assert results[0].status == "text_match"
    assert results[0].asr_segment_indices == (0,)
    assert results[0].similarity == 1.0
    assert results[1].status == "text_differs"
    assert results[1].asr_segment_indices == (1,)
    assert results[1].similarity is not None and results[1].similarity < 1.0


def test_reports_missing_asr_overlap_and_language_mismatch():
    cue = [{"cue_index": 1, "start_seconds": 5.0, "end_seconds": 6.0, "text": "Hello"}]
    assert compare_subtitle_segments(cue, [])[0].status == "no_asr_overlap"

    mismatch = compare_subtitle_segments(
        cue,
        [{"start_seconds": 5.0, "end_seconds": 6.0, "text": "Hello"}],
        subtitle_language="th",
        asr_language="en",
    )[0]
    assert mismatch.status == "incomparable_language"
    assert mismatch.similarity is None


def test_ignores_asr_segments_outside_subtitle_time_range():
    cue = [{"cue_index": 3, "start_seconds": 1.0, "end_seconds": 2.0, "text": "Hi"}]
    asr = [{"start_seconds": 2.0, "end_seconds": 3.0, "text": "Hi"}]
    result = compare_subtitle_segments(cue, asr)[0]
    assert result.status == "no_asr_overlap"
