"""SQLite/PostgreSQL persistence and queue layer.

Set VOXA_DATABASE_URL to use Neon/PostgreSQL. Without it, local SQLite is used.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class _PostgresConnection:
    """Small qmark-compatible adapter so existing storage queries work on psycopg."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def __enter__(self) -> "_PostgresConnection":
        self._connection.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        return bool(self._connection.__exit__(exc_type, exc, traceback))

    def execute(self, sql: str, parameters: tuple[Any, ...] = ()) -> Any:
        statement = sql.replace("?", "%s")
        ignore_insert = statement.lstrip().upper().startswith("INSERT OR IGNORE INTO ")
        if ignore_insert:
            statement = statement.replace("INSERT OR IGNORE INTO", "INSERT INTO", 1)
            statement = statement.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
        return self._connection.execute(statement, parameters)


def database_path() -> Path:
    return Path(os.getenv("VOXA_VISION_DB_PATH", "./data/voxa_vision.sqlite3"))


def connect() -> Any:
    database_url = os.getenv("VOXA_DATABASE_URL") or os.getenv("DATABASE_URL")
    if database_url:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - exercised in deployment
            raise RuntimeError(
                "VOXA_DATABASE_URL is set but psycopg is not installed."
            ) from exc
        connection = psycopg.connect(
            database_url,
            row_factory=dict_row,
            connect_timeout=int(os.getenv("VOXA_DB_CONNECT_TIMEOUT", "10")),
        )
        return _PostgresConnection(connection)

    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        # Create jobs before session_jobs: PostgreSQL validates referenced tables
        # at CREATE TABLE time, while SQLite is more permissive.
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
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS session_jobs (
                session_id TEXT NOT NULL REFERENCES research_sessions(session_id) ON DELETE CASCADE,
                job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                attached_at TEXT NOT NULL,
                PRIMARY KEY (session_id, job_id)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_status_created_at ON jobs (status, created_at)"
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
    database_url = os.getenv("VOXA_DATABASE_URL") or os.getenv("DATABASE_URL")
    with connect() as connection:
        if status == "processing" and metadata.get("worker_id"):
            serialized = json.dumps(metadata)
            if database_url:
                connection.execute(
                    """UPDATE jobs
                    SET status = ?, metadata_json = (
                        CAST(? AS jsonb) || jsonb_build_object(
                            'heartbeat_at', metadata_json::jsonb -> 'heartbeat_at',
                            'worker_id', metadata_json::jsonb -> 'worker_id'
                        )
                    )::text
                    WHERE job_id = ? AND status = 'processing'
                      AND metadata_json::jsonb ->> 'worker_id' = ?""",
                    (status, serialized, job_id, metadata["worker_id"]),
                )
            else:
                connection.execute(
                    """UPDATE jobs
                    SET status = ?, metadata_json = json_set(
                        ?, '$.heartbeat_at', json_extract(metadata_json, '$.heartbeat_at'),
                        '$.worker_id', json_extract(metadata_json, '$.worker_id')
                    )
                    WHERE job_id = ? AND status = 'processing'
                      AND json_extract(metadata_json, '$.worker_id') = ?""",
                    (status, serialized, job_id, metadata["worker_id"]),
                )
            return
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
        metadata["worker_id"] = os.getenv("VOXA_WORKER_ID") or str(uuid.uuid4())
        metadata["heartbeat_at"] = utc_now().isoformat()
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


def heartbeat_job(job_id: str, worker_id: str, heartbeat_at: str) -> bool:
    """Refresh a job lease without replacing stage or result metadata."""
    database_url = os.getenv("VOXA_DATABASE_URL") or os.getenv("DATABASE_URL")
    with connect() as connection:
        if database_url:
            cursor = connection.execute(
                """UPDATE jobs
                SET metadata_json = jsonb_set(
                    jsonb_set(metadata_json::jsonb, '{heartbeat_at}', to_jsonb(?::text), true),
                    '{worker_id}', to_jsonb(?::text), true
                )::text
                WHERE job_id = ? AND status = 'processing'
                  AND metadata_json::jsonb ->> 'worker_id' = ?""",
                (heartbeat_at, worker_id, job_id, worker_id),
            )
        else:
            cursor = connection.execute(
                """UPDATE jobs
                SET metadata_json = json_set(
                    metadata_json, '$.heartbeat_at', ?, '$.worker_id', ?
                )
                WHERE job_id = ? AND status = 'processing'
                  AND json_extract(metadata_json, '$.worker_id') = ?""",
                (heartbeat_at, worker_id, job_id, worker_id),
            )
    return cursor.rowcount == 1


def recover_interrupted_jobs(stale_after_seconds: int = 180) -> int:
    """Requeue only jobs whose worker lease has expired; leave legacy jobs untouched."""
    cutoff = utc_now().timestamp() - max(30, stale_after_seconds)
    recovered = 0
    with connect() as connection:
        rows = connection.execute(
            "SELECT job_id, metadata_json FROM jobs WHERE status = 'processing'"
        ).fetchall()
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            heartbeat_at = metadata.get("heartbeat_at")
            if not heartbeat_at:
                continue
            try:
                heartbeat_time = datetime.fromisoformat(
                    str(heartbeat_at).replace("Z", "+00:00")
                ).timestamp()
            except (TypeError, ValueError, OverflowError):
                continue
            if heartbeat_time >= cutoff:
                continue
            metadata["stage"] = "queued"
            metadata["recovery_reason"] = "worker_heartbeat_expired"
            metadata.pop("worker_id", None)
            metadata.pop("heartbeat_at", None)
            database_url = os.getenv("VOXA_DATABASE_URL") or os.getenv("DATABASE_URL")
            if database_url:
                cursor = connection.execute(
                    """UPDATE jobs SET status = 'queued', metadata_json = ?
                    WHERE job_id = ? AND status = 'processing'
                      AND metadata_json::jsonb ->> 'heartbeat_at' = ?""",
                    (json.dumps(metadata), row["job_id"], str(heartbeat_at)),
                )
            else:
                cursor = connection.execute(
                    """UPDATE jobs SET status = 'queued', metadata_json = ?
                    WHERE job_id = ? AND status = 'processing'
                      AND json_extract(metadata_json, '$.heartbeat_at') = ?""",
                    (json.dumps(metadata), row["job_id"], str(heartbeat_at)),
                )
            recovered += int(cursor.rowcount == 1)
    return recovered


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


def create_research_session(session_id: str, title: str, created_at: str) -> None:
    with connect() as connection:
        connection.execute(
            "INSERT INTO research_sessions (session_id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title, created_at),
        )


def rename_research_session(session_id: str, title: str) -> bool:
    """Update a saved session title without changing attached jobs."""
    with connect() as connection:
        cursor = connection.execute(
            "UPDATE research_sessions SET title = ? WHERE session_id = ?",
            (title, session_id),
        )
    return cursor.rowcount == 1


def attach_job_to_session(session_id: str, job_id: str, attached_at: str) -> bool:
    """Attach an existing job to a session; return False if either is missing."""
    with connect() as connection:
        session = connection.execute(
            "SELECT 1 FROM research_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        job = connection.execute(
            "SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if session is None or job is None:
            return False
        connection.execute(
            "INSERT OR IGNORE INTO session_jobs (session_id, job_id, attached_at) VALUES (?, ?, ?)",
            (session_id, job_id, attached_at),
        )
    return True


def detach_job_from_session(session_id: str, job_id: str) -> bool:
    """Remove a job link from a session without deleting the underlying job."""
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM session_jobs WHERE session_id = ? AND job_id = ?",
            (session_id, job_id),
        )
    return cursor.rowcount == 1


def get_research_session(session_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        session = connection.execute(
            "SELECT session_id, title, created_at FROM research_sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if session is None:
            return None
        rows = connection.execute(
            """SELECT j.*, sj.attached_at FROM session_jobs sj
            JOIN jobs j ON j.job_id = sj.job_id
            WHERE sj.session_id = ? ORDER BY sj.attached_at, j.created_at""",
            (session_id,),
        ).fetchall()
    jobs = []
    for row in rows:
        item = dict(row)
        item["media_accessible"] = bool(item["media_accessible"])
        item["metadata"] = json.loads(item.pop("metadata_json"))
        jobs.append(item)
    return {**dict(session), "jobs": jobs}


def list_research_sessions() -> list[dict[str, Any]]:
    """Return saved sessions with job counts, newest first."""
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT
                s.session_id,
                s.title,
                s.created_at,
                COUNT(j.job_id) AS job_count,
                SUM(CASE WHEN j.status = 'completed' THEN 1 ELSE 0 END) AS completed_count,
                SUM(CASE WHEN j.job_id IS NOT NULL AND j.status != 'completed' THEN 1 ELSE 0 END) AS pending_count
            FROM research_sessions s
            LEFT JOIN session_jobs sj ON sj.session_id = s.session_id
            LEFT JOIN jobs j ON j.job_id = sj.job_id
            GROUP BY s.session_id, s.title, s.created_at
            ORDER BY s.created_at DESC, s.session_id
            """
        ).fetchall()
    return [
        {
            **dict(row),
            "completed_count": row["completed_count"] or 0,
            "pending_count": row["pending_count"] or 0,
        }
        for row in rows
    ]
