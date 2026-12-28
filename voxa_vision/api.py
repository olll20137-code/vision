"""FastAPI application for Voxa Vision."""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status

from . import __version__
from .analysis import analyze_local_media
from .models import CreateJobRequest, JobResponse
from .sources import assess_video_url
from .storage import get_job, initialize_database, insert_job, update_job, utc_now


MAX_UPLOAD_BYTES = int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
UPLOAD_ROOT = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
RESULT_ROOT = Path(os.getenv("VOXA_RESULT_DIR", "./data/results"))
SUPPORTED_LANGUAGES = {"en", "ru", "th"}


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("VOXA_VISION_API_KEY", "")
    if expected and (x_api_key is None or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="Voxa Vision API",
    version=__version__,
    description="Evidence-first video analysis API with local upload processing.",
    lifespan=lifespan,
)


def _process_uploaded_media(job_id: str, media_path: str, language: str) -> None:
    """Run the first complete processing chain for an uploaded media file."""
    update_job(job_id, status="processing", metadata={"stage": "media_analysis"})
    try:
        result = analyze_local_media(
            media_path,
            RESULT_ROOT / job_id,
            language=language,
        )
        update_job(
            job_id,
            status="completed",
            metadata={"stage": "completed", "result": result},
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            metadata={"stage": "failed", "error": str(exc)[:1000]},
        )
    finally:
        try:
            Path(media_path).unlink(missing_ok=True)
        except OSError:
            pass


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
    try:
        source = assess_video_url(str(request.url))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    job = {
        "job_id": str(uuid4()),
        "status": "awaiting_media_access",
        "platform": source.platform,
        "source_url": source.normalized_url,
        "access_mode": source.access_mode,
        "media_accessible": source.media_accessible,
        "explanation": source.explanation,
        "created_at": utc_now().isoformat(),
        "metadata": {"stage": "source_assessment", "core_version": __version__},
    }
    insert_job(job)
    return JobResponse(**job)


@app.post(
    "/v1/uploads",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_api_key)],
)
async def upload_media(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: str = Form(default="en"),
) -> JobResponse:
    """Accept a user-provided media file and queue local processing."""
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail="language must be en, ru, or th")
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
        "explanation": "User-provided media was received and queued for local analysis.",
        "created_at": utc_now().isoformat(),
        "metadata": {"stage": "queued", "language": language, "upload_bytes": total},
    }
    insert_job(job)
    background_tasks.add_task(_process_uploaded_media, job_id, str(media_path), language)
    return JobResponse(**job)


@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobResponse,
    dependencies=[Depends(verify_api_key)],
)
async def read_job(job_id: str) -> JobResponse:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse(**job)
