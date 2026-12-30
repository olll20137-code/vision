"""FastAPI application for Voxa Vision."""
from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from . import __version__
from .models import CreateJobRequest, JobResponse
from .evidence_package import build_evidence_package
from .sources import assess_video_url
from .storage import (attach_job_to_session, detach_job_from_session, create_research_session, get_job, get_research_session, initialize_database, list_research_sessions, insert_job, utc_now)
from .web_ui import INDEX_HTML
from .mcp_tools import mcp


MAX_UPLOAD_BYTES = int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
UPLOAD_ROOT = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
RESULT_ROOT = Path(os.getenv("VOXA_RESULT_DIR", "./data/results"))
SUPPORTED_LANGUAGES = {"auto", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo", "yue", "zh"}


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("VOXA_VISION_API_KEY", "")
    if expected and (x_api_key is None or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    # FastMCP's session manager is single-use. Only start it when the
    # dedicated MCP secret is configured; REST-only tests and local API use
    # can start/stop the FastAPI lifespan repeatedly without consuming it.
    if os.getenv("VOXA_MCP_API_KEY"):
        async with mcp.session_manager.run():
            yield
    else:
        yield


app = FastAPI(
    title="Voxa Vision API",
    version=__version__,
    description="Evidence-first video analysis API with SQLite or PostgreSQL-backed persistence.",
    lifespan=lifespan,
)




@app.middleware("http")
async def protect_mcp_endpoint(request, call_next):
    """Require a dedicated bearer key for the remote MCP interface."""
    if request.url.path == "/mcp" or request.url.path.startswith("/mcp/"):
        expected = os.getenv("VOXA_MCP_API_KEY", "")
        if not expected:
            return JSONResponse(
                status_code=503,
                content={"detail": "MCP authentication is not configured."},
            )
        supplied = request.headers.get("authorization", "")
        prefix = "Bearer "
        token = supplied[len(prefix):] if supplied.startswith(prefix) else ""
        if not token or not hmac.compare_digest(token, expected):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid bearer token."},
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


def _sanitize_result(value):
    """Remove internal paths from nested result data before API serialization."""
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if key in {"media_path", "result_dir"}:
                continue
            if key in {"path", "image_path"} and isinstance(item, str):
                sanitized[key] = Path(item).name
            else:
                sanitized[key] = _sanitize_result(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_result(item) for item in value]
    return value


def _public_job(job: dict) -> dict:
    """Do not expose internal filesystem paths through the API."""
    public = dict(job)
    public["metadata"] = _sanitize_result(dict(job.get("metadata", {})))
    public["metadata"].pop("media_path", None)
    public["metadata"].pop("result_dir", None)
    return public


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def browser_interface() -> HTMLResponse:
    """Serve the dependency-free local browser interface."""
    return HTMLResponse(INDEX_HTML)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "voxa-vision", "version": __version__}


@app.post(
    "/v1/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
)
async def create_job(request: CreateJobRequest) -> JobResponse:
    if request.language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail="language must be auto or a supported Whisper language code")
    try:
        source = assess_video_url(str(request.url))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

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
            (
                "Wikimedia Commons file page accepted for authorized public-media acquisition."
                if source.platform == "wikimedia_commons"
                else "Public YouTube URL accepted for single-video retrieval; platform access will be verified by the worker."
                if source.platform == "youtube"
                else "TikTok URL accepted for retrieval through the configured private Cobalt instance; access and media availability will be verified by the worker."
                if source.platform == "tiktok"
                else "Direct HTTPS media URL accepted for guarded retrieval; media bytes are not yet verified."
            )
            if can_acquire else source.explanation
        ),
        "created_at": utc_now().isoformat(),
        "metadata": {
            "stage": "queued" if can_acquire else "source_assessment",
            "core_version": __version__,
            "language": request.language,
            **({"result_dir": str(RESULT_ROOT / job_id),
                "media_acquisition": (
                    "wikimedia_commons_api"
                    if source.platform == "wikimedia_commons"
                    else "yt_dlp_public_video"
                    if source.platform == "youtube"
                    else "cobalt_tiktok_api"
                    if source.platform == "tiktok"
                    else "direct_https_url"
                )} if can_acquire else {}),
        },
    }
    insert_job(job)
    return JobResponse(**_public_job(job))


@app.post(
    "/v1/uploads",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
)
async def upload_media(
    file: UploadFile = File(...),
    language: str = Form(default="auto"),
) -> JobResponse:
    """Accept a user-provided media file and enqueue it for the worker."""
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail="language must be auto or a supported Whisper language code")
    suffix = Path(file.filename or "").suffix.lower()
    if len(suffix) > 12 or not suffix.replace(".", "").isalnum():
        suffix = ".media"

    job_id = str(uuid4())
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    media_path = UPLOAD_ROOT / f"{job_id}{suffix}"
    total = 0
    try:
        with media_path.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Media file exceeds upload limit")
                destination.write(chunk)
    except Exception:
        media_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total == 0:
        media_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded media file is empty")

    job = {
        "job_id": job_id,
        "status": "queued",
        "platform": "upload",
        "source_url": f"uploaded://{file.filename or 'media'}",
        "access_mode": "user_provided_file",
        "media_accessible": True,
        "explanation": "User-provided media was received and added to the processing queue.",
        "created_at": utc_now().isoformat(),
        "metadata": {
            "stage": "queued",
            "language": language,
            "upload_bytes": total,
            "media_path": str(media_path),
            "result_dir": str(RESULT_ROOT / job_id),
        },
    }
    insert_job(job)
    return JobResponse(**_public_job(job))


@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobResponse,
    dependencies=[Depends(verify_api_key)],
)
async def read_job(job_id: str) -> JobResponse:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse(**_public_job(job))

@app.get(
    "/v1/jobs/{job_id}/frames/{frame_index}",
    dependencies=[Depends(verify_api_key)],
)
async def read_job_frame(job_id: str, frame_index: int) -> FileResponse:
    """Serve one extracted frame only from the completed job result directory."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Frame images are available only after processing is completed")
    analysis = (job.get("metadata") or {}).get("result")
    visual = analysis.get("visual_analysis") if isinstance(analysis, dict) else None
    frames = visual.get("frame_results") if isinstance(visual, dict) else None
    if not isinstance(frames, list) or not 0 <= frame_index < len(frames):
        raise HTTPException(status_code=404, detail="Frame not found")
    frame = frames[frame_index]
    if not isinstance(frame, dict) or frame.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Frame image is not available")
    result_dir_value = (job.get("metadata") or {}).get("result_dir")
    image_path_value = frame.get("image_path")
    if not isinstance(result_dir_value, str) or not isinstance(image_path_value, str):
        raise HTTPException(status_code=404, detail="Frame image is not available")
    try:
        result_dir = Path(result_dir_value).resolve(strict=True)
        image_path = Path(image_path_value).resolve(strict=True)
        image_path.relative_to(result_dir)
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Frame image is not available")
    if not image_path.is_file() or image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=404, detail="Frame image is not available")
    return FileResponse(image_path)

@app.get(
    "/v1/jobs/{job_id}/context",
    dependencies=[Depends(verify_api_key)],
)
async def read_job_context(
    job_id: str,
    at_seconds: float = Query(..., ge=0),
    radius_seconds: float = Query(default=5.0, ge=0, le=60),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict:
    """Return timestamp-bounded evidence from one completed media job."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Moment context is available only after processing is completed.")
    analysis = (job.get("metadata") or {}).get("result")
    if not isinstance(analysis, dict):
        raise HTTPException(status_code=409, detail="Completed job has no analysis result.")
    duration_seconds = analysis.get("duration_seconds")
    if isinstance(duration_seconds, (int, float)) and at_seconds > duration_seconds:
        raise HTTPException(
            status_code=422,
            detail=f"Timestamp exceeds media duration ({duration_seconds:.3f} seconds).",
        )
    timeline = analysis.get("evidence_timeline")
    if not isinstance(timeline, list):
        raise HTTPException(status_code=409, detail="Evidence timeline is not available for this job.")
    start_seconds = max(0.0, at_seconds - radius_seconds)
    end_seconds = at_seconds + radius_seconds
    evidence = [
        item for item in timeline
        if isinstance(item, dict)
        and isinstance(item.get("timestamp_seconds"), (int, float))
        and isinstance(item.get("end_seconds"), (int, float))
        and item["timestamp_seconds"] <= end_seconds
        and item["end_seconds"] >= start_seconds
    ]
    total_count = len(evidence)
    page = evidence[offset:offset + limit]
    frame_indices = sorted({
        item["source"]["frame_index"]
        for item in page
        if item.get("evidence_type") in {"frame_caption", "frame_object_detection"}
        and isinstance(item.get("source"), dict)
        and isinstance(item["source"].get("frame_index"), int)
        and item["source"]["frame_index"] >= 0
    })
    return _sanitize_result({
        "job_id": job_id,
        "requested_at_seconds": at_seconds,
        "range_seconds": {"start": start_seconds, "end": end_seconds},
        "evidence_count": total_count,
        "returned_count": len(page),
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(page) < total_count,
        "evidence": page,
        "source_frames": [
            {"frame_index": index, "endpoint": f"/v1/jobs/{job_id}/frames/{index}"}
            for index in frame_indices
        ],
        "interpretation_limit": (
            "Records are selected by timestamp overlap only. Their proximity does not prove "
            "semantic relevance, speaker identity, causation, or continuous visual activity."
        ),
    })


@app.get(
    "/v1/jobs/{job_id}/moments",
    dependencies=[Depends(verify_api_key)],
)
async def read_job_moments(job_id: str) -> dict:
    """List detected temporal context windows for navigating a completed clip."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Moment navigation is available only after processing is completed.")
    analysis = (job.get("metadata") or {}).get("result")
    if not isinstance(analysis, dict):
        raise HTTPException(status_code=409, detail="Completed job has no analysis result.")
    windows = analysis.get("evidence_context_windows")
    if not isinstance(windows, list):
        raise HTTPException(status_code=409, detail="Detected context windows are not available for this job.")
    summaries = analysis.get("scene_evidence_summaries")
    summary_by_id = {
        item.get("summary_id"): item
        for item in summaries if isinstance(item, dict)
    } if isinstance(summaries, list) else {}
    moments = []
    for window in windows:
        if not isinstance(window, dict):
            continue
        summary = summary_by_id.get(window.get("window_id"), {})
        indices = window.get("timeline_indices")
        visual = summary.get("visual_observations", {}) if isinstance(summary, dict) else {}
        audio = summary.get("audio_observations", {}) if isinstance(summary, dict) else {}
        subtitles = summary.get("subtitle_observations", []) if isinstance(summary, dict) else []
        moments.append({
            "moment_id": window.get("window_id"),
            "start_seconds": window.get("start_seconds"),
            "end_seconds": window.get("end_seconds"),
            "anchor_count": len(window.get("anchors", [])),
            "anchors": window.get("anchors", []),
            "evidence_count": len(indices) if isinstance(indices, list) else 0,
            "visual_caption_count": len(visual.get("frame_captions", [])),
            "object_detection_count": len(visual.get("object_detections", [])),
            "visual_change_count": len(visual.get("sampled_frame_changes", [])),
            "scene_cut_count": len(visual.get("candidate_scene_cuts", [])),
            "transcript_count": len(audio.get("transcript_segments", [])),
            "speaker_turn_count": len(audio.get("speaker_turns", [])),
            "subtitle_count": len(subtitles),
            "truncated": bool(window.get("truncated", False)),
            "omitted_window_count": int(window.get("omitted_window_count", 0) or 0),
            "interpretation_limit": window.get("interpretation_limit"),
        })
    return _sanitize_result({
        "job_id": job_id,
        "duration_seconds": analysis.get("duration_seconds"),
        "moment_count": len(moments),
        "moments": moments,
        "interpretation_limit": (
            "Moments are candidate windows around sampled-frame changes or candidate scene cuts. "
            "They are navigation aids based on timestamps, not confirmed semantic scenes or actions."
        ),
    })


@app.get(
    "/v1/jobs/{job_id}/evidence",
    dependencies=[Depends(verify_api_key)],
)
async def read_job_evidence(job_id: str) -> dict:
    """Return a portable evidence handoff for a completed analysis job."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail="Evidence package is available only after processing is completed.",
        )
    try:
        package = build_evidence_package(job)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _sanitize_result(package)



@app.get(
    "/v1/jobs/{job_id}/evidence/download",
    dependencies=[Depends(verify_api_key)],
)
async def download_job_evidence(job_id: str) -> Response:
    """Download the portable evidence handoff as a UTF-8 JSON attachment."""
    package = await read_job_evidence(job_id)
    safe_job_id = "".join(char for char in job_id if char.isalnum() or char in "-_")
    filename = f"voxa-evidence-{safe_job_id or 'job'}.json"
    payload = json.dumps(package, ensure_ascii=False, indent=2) + "\n"
    return Response(
        content=payload.encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get(
    "/v1/sessions",
    dependencies=[Depends(verify_api_key)],
)
async def read_research_sessions() -> dict:
    """List saved research sessions and their processing counts."""
    return {"sessions": list_research_sessions()}


@app.post(
    "/v1/sessions",
    dependencies=[Depends(verify_api_key)],
)
async def create_session(payload: dict) -> dict:
    """Create a research session for grouping multiple independent media jobs."""
    title = payload.get("title", "Voxa research session")
    if not isinstance(title, str) or not title.strip() or len(title) > 200:
        raise HTTPException(status_code=422, detail="title must be 1–200 characters")
    session_id = str(uuid4())
    created_at = utc_now().isoformat()
    create_research_session(session_id, title.strip(), created_at)
    return {"session_id": session_id, "title": title.strip(), "created_at": created_at}


@app.patch(
    "/v1/sessions/{session_id}",
    dependencies=[Depends(verify_api_key)],
)
async def rename_session(session_id: str, payload: dict) -> dict:
    """Rename a saved research session."""
    title = payload.get("title")
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > 200:
        raise HTTPException(status_code=422, detail="title must be 1–200 characters")
    from .storage import rename_research_session
    if not rename_research_session(session_id, title.strip()):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "title": title.strip(), "status": "renamed"}


@app.post(
    "/v1/sessions/{session_id}/jobs/{job_id}",
    dependencies=[Depends(verify_api_key)],
)
async def attach_session_job(session_id: str, job_id: str) -> dict:
    if not attach_job_to_session(session_id, job_id, utc_now().isoformat()):
        raise HTTPException(status_code=404, detail="Session or job not found")
    return {"session_id": session_id, "job_id": job_id, "status": "attached"}


@app.delete(
    "/v1/sessions/{session_id}/jobs/{job_id}",
    dependencies=[Depends(verify_api_key)],
)
async def detach_session_job(session_id: str, job_id: str) -> dict:
    """Remove a job from a session without deleting its job or media."""
    if not detach_job_from_session(session_id, job_id):
        raise HTTPException(status_code=404, detail="Session job link not found")
    return {"session_id": session_id, "job_id": job_id, "status": "detached"}


@app.get(
    "/v1/sessions/{session_id}/jobs/{job_id}/evidence",
    dependencies=[Depends(verify_api_key)],
)
async def read_session_clip_evidence(session_id: str, job_id: str) -> dict:
    """Return one clip's evidence only when it belongs to the requested session."""
    session = get_research_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    job = next((item for item in session["jobs"] if item["job_id"] == job_id), None)
    if job is None:
        raise HTTPException(status_code=404, detail="Job is not attached to this session")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Clip evidence is available only after processing is completed.")
    try:
        package = build_evidence_package(job)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _sanitize_result({
        "session_id": session_id,
        "clip": {
            "job_id": job_id,
            "platform": job["platform"],
            "source_url": job["source_url"],
            "language": package["job"].get("language"),
            "evidence": package["evidence"],
            "limitations": package["limitations"],
        },
    })


@app.get(
    "/v1/sessions/{session_id}/evidence",
    dependencies=[Depends(verify_api_key)],
)
async def read_session_evidence(session_id: str) -> dict:
    """Return completed per-video evidence grouped into one research session."""
    session = get_research_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    clips = []
    pending = []
    for job in session["jobs"]:
        if job["status"] != "completed":
            pending.append({"job_id": job["job_id"], "status": job["status"]})
            continue
        try:
            package = build_evidence_package(job)
        except ValueError:
            pending.append({"job_id": job["job_id"], "status": "missing_analysis"})
            continue
        clips.append({
            "job_id": job["job_id"],
            "platform": job["platform"],
            "source_url": job["source_url"],
            "language": package["job"].get("language"),
            "evidence": package["evidence"],
            "limitations": package["limitations"],
        })
    return _sanitize_result({
        "package_type": "voxa_vision_research_session",
        "schema_version": "1.0",
        "session": {
            "session_id": session["session_id"],
            "title": session["title"],
            "created_at": session["created_at"],
        },
        "clip_count": len(clips),
        "pending_jobs": pending,
        "clips": clips,
        "cross_video_identity_policy": (
            "Each clip is an independent recording. Object track IDs and diarization "
            "speaker IDs are local to their source video and must never be treated as "
            "matching identities across clips. Similar labels, names, or transcript "
            "phrases are not proof that two observations refer to the same entity."
        ),
    })


@app.get(
    "/v1/sessions/{session_id}/comparison",
    dependencies=[Depends(verify_api_key)],
)
async def compare_research_session(session_id: str) -> dict:
    """Build a conservative cross-clip transcript index for a saved session."""
    from .session_comparison import build_session_comparison
    session = get_research_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    clips = []
    pending = []
    for job in session["jobs"]:
        if job["status"] != "completed":
            pending.append({"job_id": job["job_id"], "status": job["status"]})
            continue
        try:
            package = build_evidence_package(job)
        except ValueError:
            pending.append({"job_id": job["job_id"], "status": "missing_analysis"})
            continue
        clips.append({
            "job_id": job["job_id"],
            "platform": job["platform"],
            "language": package["job"].get("language"),
            "evidence": package["evidence"],
        })
    comparison = build_session_comparison(clips)
    from .visual_session_comparison import build_visual_observation_candidates
    comparison.update(build_visual_observation_candidates(clips))
    comparison["session"] = {
        "session_id": session["session_id"],
        "title": session["title"],
        "created_at": session["created_at"],
    }
    comparison["pending_jobs"] = pending
    return _sanitize_result(comparison)


@app.get(
    "/v1/sessions/{session_id}/evidence/download",
    dependencies=[Depends(verify_api_key)],
)
async def download_session_evidence(session_id: str) -> Response:
    """Download the complete research-session handoff as UTF-8 JSON."""
    package = read_session_evidence(session_id)
    safe_session_id = "".join(
        char for char in session_id if char.isalnum() or char in "-_"
    )
    filename = f"voxa-session-{safe_session_id or 'session'}.json"
    payload = json.dumps(package, ensure_ascii=False, indent=2) + "\n"
    return Response(
        content=payload.encode("utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Keep the MCP endpoint at /mcp while preserving the existing REST API routes.
# The host FastAPI lifespan starts the MCP session manager above.
app.mount("/", mcp.streamable_http_app())
