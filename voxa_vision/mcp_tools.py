"""MCP tools exposing the narrow Voxa video-analysis workflow."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .evidence_package import build_evidence_package
from .sources import assess_video_url
from .storage import get_job, insert_job, utc_now

from .asr import _SUPPORTED_LANGUAGE_CODES

SUPPORTED_LANGUAGES = {"auto", *_SUPPORTED_LANGUAGE_CODES}
import os
from pathlib import Path
_ALLOWED_HOSTS = [item.strip() for item in os.getenv("VOXA_MCP_ALLOWED_HOSTS", "localhost:*,127.0.0.1:*,testserver").split(",") if item.strip()]
mcp = FastMCP("Voxa Vision", streamable_http_path="/mcp", transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=_ALLOWED_HOSTS, allowed_origins=[]))


def _sanitize(value: Any) -> Any:
    """Remove private filesystem paths before returning evidence to ChatGPT."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"media_path", "result_dir"}:
                continue
            if key in {"path", "image_path"} and isinstance(item, str):
                result[key] = item.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            else:
                result[key] = _sanitize(item)
        return result
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


@mcp.tool()
def voxa_submit_video(url: str, language: str = "auto") -> dict[str, Any]:
    """Submit an HTTPS video or audio URL to Voxa Vision. Supports automatic detection and Whisper language codes."""
    if language not in SUPPORTED_LANGUAGES:
        return {"error": "unsupported_language", "supported_languages": sorted(SUPPORTED_LANGUAGES)}
    try:
        source = assess_video_url(url)
    except ValueError as exc:
        return {"error": "unsupported_source", "message": str(exc)}

    job_id = str(uuid4())
    can_acquire = source.platform in {"wikimedia_commons", "direct_media", "youtube", "tiktok"} and source.access_mode != "assessment_only"
    job = {
        "job_id": job_id,
        "status": "queued" if can_acquire else "awaiting_media_access",
        "platform": source.platform,
        "source_url": source.normalized_url,
        "access_mode": source.access_mode,
        "media_accessible": False,
        "explanation": (
            "Wikimedia Commons file page accepted for authorized public-media acquisition."
            if source.platform == "wikimedia_commons"
            else "Public YouTube URL accepted for single-video retrieval; platform access will be verified by the worker."
            if source.platform == "youtube"
            else "TikTok URL accepted for retrieval through the configured private Cobalt instance; access and media availability will be verified by the worker."
            if source.platform == "tiktok"
            else "Direct HTTPS media URL accepted for guarded retrieval; media bytes are not yet verified."
            if source.platform == "direct_media"
            else source.explanation
        ),
        "created_at": utc_now().isoformat(),
        "metadata": {
            "stage": "queued" if can_acquire else "source_assessment",
            "language": language,
            **({"result_dir": str(Path(os.getenv("VOXA_RESULT_DIR", "./data/results")) / job_id)} if can_acquire else {}),
            **({"media_acquisition": "wikimedia_commons_api" if source.platform == "wikimedia_commons" else "yt_dlp_public_video" if source.platform == "youtube" else "cobalt_tiktok_api" if source.platform == "tiktok" else "direct_https_url"} if can_acquire else {}),
        },
    }
    insert_job(job)
    return {
        "job_id": job_id,
        "status": job["status"],
        "platform": job["platform"],
        "language": language,
        "media_accessible": False,
        "explanation": job["explanation"],
        "next_step": (
            "Poll voxa_get_job_status with this job_id. Retrieve evidence only after status is completed."
            if can_acquire
            else "This page URL is not currently downloadable by Voxa. Supply an accessible direct HTTPS media URL or upload the file."
        ),
    }


@mcp.tool()
def voxa_get_job_status(job_id: str) -> dict[str, Any]:
    """Get the processing status and stage for a Voxa job."""
    job = get_job(job_id)
    if job is None:
        return {"error": "job_not_found", "job_id": job_id}
    metadata = job.get("metadata") or {}
    result = {
        "job_id": job_id,
        "status": job.get("status"),
        "stage": metadata.get("stage", job.get("status")),
        "platform": job.get("platform"),
        "language": metadata.get("language"),
        "explanation": job.get("explanation"),
    }
    if job.get("status") == "failed":
        result["error"] = metadata.get("error", "Processing failed.")
    if job.get("status") == "completed":
        result["next_step"] = "Call voxa_get_evidence to retrieve the timestamped evidence handoff."
    return result


@mcp.tool()
def voxa_get_evidence(job_id: str) -> dict[str, Any]:
    """Retrieve the full timestamped evidence package for a completed Voxa job."""
    job = get_job(job_id)
    if job is None:
        return {"error": "job_not_found", "job_id": job_id}
    if job.get("status") != "completed":
        return {
            "error": "evidence_not_ready",
            "job_id": job_id,
            "status": job.get("status"),
            "message": "Evidence is available only after the job status is completed.",
        }
    try:
        package = build_evidence_package(job)
    except ValueError as exc:
        return {"error": "evidence_unavailable", "message": str(exc), "job_id": job_id}
    return _sanitize(package)
