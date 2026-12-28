"""API data models."""
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, HttpUrl


class CreateJobRequest(BaseModel):
    url: HttpUrl


class JobResponse(BaseModel):
    job_id: str
    status: Literal["created", "awaiting_media_access"]
    platform: str
    source_url: str
    access_mode: str
    media_accessible: bool
    explanation: str
    created_at: datetime
