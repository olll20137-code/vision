"""API data models."""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, HttpUrl


class CreateJobRequest(BaseModel):
    url: HttpUrl
    language: Literal["en", "ru", "th"] = "en"


class JobResponse(BaseModel):
    job_id: str
    status: Literal[
        "created", "awaiting_media_access", "queued", "processing",
        "completed", "failed",
    ]
    platform: str
    source_url: str
    access_mode: str
    media_accessible: bool
    explanation: str
    created_at: datetime
    metadata: dict[str, Any] = {}
