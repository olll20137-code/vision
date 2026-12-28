"""Small SQLite persistence and queue layer."""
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


def claim_next_job() -> dict[str, Any] | None:
    """Atomically claim the oldest queued job for one worker."""
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        metadata = json.loads(row["metadata_json"])
        metadata["stage"] = "processing"
        cursor = connection.execute(
            """UPDATE jobs SET status = 'processing', metadata_json = ?
            WHERE job_id = ? AND status = 'queued'""",
            (json.dumps(metadata), row["job_id"]),
        )
        if cursor.rowcount != 1:
            return None
        job = dict(row)
        job["status"] = "processing"
        job["metadata"] = metadata
        job["media_accessible"] = bool(job["media_accessible"])
        job.pop("metadata_json", None)
        return job


def recover_interrupted_jobs() -> int:
    """Requeue work left in processing state after a worker restart."""
    with connect() as connection:
        rows = connection.execute(
            "SELECT job_id, metadata_json FROM jobs WHERE status = 'processing'"
        ).fetchall()
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            metadata["stage"] = "queued"
            connection.execute(
                "UPDATE jobs SET status = 'queued', metadata_json = ? WHERE job_id = ?",
                (json.dumps(metadata), row["job_id"]),
            )
    return len(rows)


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
