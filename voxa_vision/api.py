"""FastAPI application for Voxa Vision Core 0.1."""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, status

from . import __version__
from .models import CreateJobRequest, JobResponse
from .sources import assess_video_url
from .storage import get_job, initialize_database, insert_job, utc_now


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
    description="Evidence-first video analysis job gateway. Core 0.1 classifies source access; it does not process media.",
    lifespan=lifespan,
)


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

    created_at = utc_now()
    job_id = str(uuid4())
    job = {
        "job_id": job_id,
        "status": "awaiting_media_access",
        "platform": source.platform,
        "source_url": source.normalized_url,
        "access_mode": source.access_mode,
        "media_accessible": source.media_accessible,
        "explanation": source.explanation,
        "created_at": created_at.isoformat(),
        "metadata": {"stage": "source_assessment", "core_version": __version__},
    }
    insert_job(job)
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
