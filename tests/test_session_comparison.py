from voxa_vision.session_comparison import build_session_comparison


def _clip(job_id, language, segments):
    return {
        "job_id": job_id,
        "platform": "upload",
        "language": language,
        "evidence": {
            "transcript": {"language": language, "segments": segments}
        },
    }


def test_repeated_exact_phrase_is_linked_across_clips_with_local_timestamps():
    result = build_session_comparison([
        _clip("clip-a", "en", [
            {"start_seconds": 1.0, "end_seconds": 2.0, "text": "Hello, world!"},
        ]),
        _clip("clip-b", "en", [
            {"start_seconds": 18.0, "end_seconds": 19.0, "text": " hello   WORLD "},
        ]),
    ])

    assert result["clip_count"] == 2
    assert len(result["transcript_index"]) == 2
    match = result["repeated_exact_phrases"][0]
    assert match["normalized_text"] == "hello world"
    assert match["clip_count"] == 2
    assert [item["job_id"] for item in match["occurrences"]] == ["clip-a", "clip-b"]
    assert [item["start_seconds"] for item in match["occurrences"]] == [1.0, 18.0]
    assert all(item["timestamp_scope"] == "source_clip_local"
               for item in result["transcript_index"])
    assert "does not establish" in match["interpretation_limit"]


def test_same_text_in_different_languages_is_not_matched():
    result = build_session_comparison([
        _clip("clip-en", "en", [
            {"start_seconds": 0, "end_seconds": 1, "text": "Hello"},
        ]),
        _clip("clip-ru", "ru", [
            {"start_seconds": 5, "end_seconds": 6, "text": "Hello"},
        ]),
    ])

    assert result["repeated_exact_phrases"] == []


def test_single_clip_phrase_is_not_reported_as_cross_clip_match():
    result = build_session_comparison([
        _clip("clip-a", "en", [
            {"start_seconds": 0, "end_seconds": 1, "text": "Only here"},
        ]),
        _clip("clip-b", "en", [
            {"start_seconds": 3, "end_seconds": 4, "text": "Different phrase"},
        ]),
    ])

    assert result["repeated_exact_phrases"] == []
    assert result["clip_count"] == 2


def test_empty_or_malformed_segments_are_skipped():
    result = build_session_comparison([
        _clip("clip-a", "en", [
            None,
            {"start_seconds": 0, "end_seconds": 1, "text": "   "},
            {"start_seconds": 1, "end_seconds": 2, "text": "Useful"},
        ]),
    ])

    assert len(result["transcript_index"]) == 1
    assert result["transcript_index"][0]["text"] == "Useful"

def test_lexical_context_candidates_link_similar_segments_across_clips_only():
    result = build_session_comparison([
        _clip("clip-a", "en", [
            {"start_seconds": 4.0, "end_seconds": 7.0,
             "text": "We should discuss the project timeline today"},
        ]),
        _clip("clip-b", "en", [
            {"start_seconds": 40.0, "end_seconds": 43.0,
             "text": "We should discuss the project timeline tomorrow"},
        ]),
    ])

    candidates = result["context_overlap_candidates"]
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["match_type"] == "same_language_lexical_context_candidate"
    assert candidate["similarity"] >= 0.5
    assert "we should discuss" in candidate["shared_three_word_phrases"]
    assert candidate["first"]["job_id"] == "clip-a"
    assert candidate["second"]["job_id"] == "clip-b"
    assert candidate["first"]["start_seconds"] == 4.0
    assert candidate["second"]["start_seconds"] == 40.0
    assert "not semantic equivalence" in candidate["interpretation_limit"]


def test_context_candidates_do_not_compare_different_languages_or_same_clip():
    result = build_session_comparison([
        _clip("clip-a", "en", [
            {"start_seconds": 0, "end_seconds": 3,
             "text": "We should discuss the project timeline today"},
            {"start_seconds": 5, "end_seconds": 8,
             "text": "We should discuss the project timeline tomorrow"},
        ]),
        _clip("clip-b", "ru", [
            {"start_seconds": 0, "end_seconds": 3,
             "text": "We should discuss the project timeline today"},
        ]),
    ])

    assert result["context_overlap_candidates"] == []

