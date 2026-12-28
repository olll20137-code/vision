"""Small SQLite persistence layer."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def database_path() -> Path:
    return Path(os.getenv("VOXA_VISION_DB_PATH", "./data/voxa_vision.sqlite3"))


def connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                platform TEXT NOT NULL,
                source_url TEXT NOT NULL,
                access_mode TEXT NOT NULL,
                media_accessible INTEGER NOT NULL,
                explanation TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )


def insert_job(job: dict[str, Any]) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT INTO jobs
            (job_id, status, platform, source_url, access_mode,
             media_accessible, explanation, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job["job_id"], job["status"], job["platform"],
                job["source_url"], job["access_mode"],
                int(job["media_accessible"]), job["explanation"],
                job["created_at"], json.dumps(job.get("metadata", {})),
            ),
        )


def update_job(job_id: str, *, status: str, metadata: dict[str, Any]) -> None:
    with connect() as connection:
        connection.execute(
            "UPDATE jobs SET status = ?, metadata_json = ? WHERE job_id = ?",
            (status, json.dumps(metadata), job_id),
        )


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["media_accessible"] = bool(result["media_accessible"])
    result["metadata"] = json.loads(result.pop("metadata_json"))
    return result


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
