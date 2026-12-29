"""Optional local OCR for text visibly rendered inside sampled video frames.

OCR output is a frame-level text observation, not a verified subtitle or speech
transcript. It is disabled unless VOXA_OCR_LANGUAGES is explicitly configured.
"""
from __future__ import annotations

import os
import re
from typing import Any


_ALLOWED_LANGUAGES = {"eng", "rus", "tha"}


def extract_screen_text(frames: list[Any]) -> dict[str, Any]:
    """Run Tesseract on sampled frames when explicitly enabled."""
    configured = os.getenv("VOXA_OCR_LANGUAGES", "").strip()
    if not configured:
        return {
            "status": "not_started",
            "backend": "tesseract",
            "languages": [],
            "frame_results": [],
            "error": "OCR is disabled; set VOXA_OCR_LANGUAGES to enable it.",
        }

    languages = sorted(set(part for part in re.split(r"[+,;\s]+", configured) if part))
    if not languages or any(language not in _ALLOWED_LANGUAGES for language in languages):
        return {
            "status": "failed",
            "backend": "tesseract",
            "languages": languages,
            "frame_results": [],
            "error": "Unsupported OCR language; allowed values are eng, rus, and tha.",
        }

    if not frames:
        return {
            "status": "not_started",
            "backend": "tesseract",
            "languages": languages,
            "frame_results": [],
            "error": "No sampled frames were available for OCR.",
        }

    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        return {
            "status": "unavailable",
            "backend": "tesseract",
            "languages": languages,
            "frame_results": [],
            "error": f"OCR dependencies are unavailable: {exc}",
        }

    language_argument = "+".join(languages)
    results = []
    for frame_index, frame in enumerate(frames):
        timestamp = getattr(frame, "timestamp_seconds", None)
        path = getattr(frame, "path", None)
        if isinstance(frame, dict):
            timestamp = frame.get("timestamp_seconds")
            path = frame.get("path")
        entry = {
            "frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "status": "failed",
            "text": "",
            "mean_confidence": None,
            "error": None,
        }
        if not isinstance(path, str) or not path:
            entry["error"] = "Frame path is missing."
            results.append(entry)
            continue
        try:
            with Image.open(path) as image:
                text = pytesseract.image_to_string(image, lang=language_argument).strip()
                data = pytesseract.image_to_data(
                    image, lang=language_argument,
                    output_type=pytesseract.Output.DICT,
                )
            confidences = []
            for raw in data.get("conf", []):
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                if value >= 0:
                    confidences.append(value)
            entry.update({
                "status": "completed",
                "text": text,
                "mean_confidence": round(sum(confidences) / len(confidences), 2) if confidences else None,
            })
        except Exception as exc:
            entry["error"] = str(exc)[:500]
        results.append(entry)

    completed = sum(item["status"] == "completed" for item in results)
    failed = len(results) - completed
    status = "completed" if failed == 0 else ("partial" if completed else "failed")
    return {
        "status": status,
        "backend": "tesseract",
        "languages": languages,
        "frames_analyzed": completed,
        "frame_results": results,
        "error": None if completed else "No frame was successfully processed by OCR.",
        "interpretation_limit": (
            "OCR captures text recognized in sampled frames only. It may omit or misread "
            "text and does not establish that the text is spoken, accurate, or continuously visible."
        ),
    }
