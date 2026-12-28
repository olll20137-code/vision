"""Durable SQLite-backed media processing worker."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .analysis import analyze_local_media
from .storage import claim_next_job, initialize_database, recover_interrupted_jobs, update_job


def run_worker_once() -> bool:
    """Process one queued upload. Returns False when the queue is empty."""
    job = claim_next_job()
    if job is None:
        return False

    metadata = job["metadata"]
    media_path = Path(metadata["media_path"])
    language = metadata.get("language", "en")
    try:
        result = analyze_local_media(
            media_path,
            Path(metadata["result_dir"]),
            language=language,
        )
        update_job(
            job["job_id"],
            status="completed",
            metadata={"stage": "completed", "language": language, "result": result},
        )
    except Exception as exc:
        update_job(
            job["job_id"],
            status="failed",
            metadata={"stage": "failed", "language": language, "error": str(exc)[:1000]},
        )
    finally:
        media_path.unlink(missing_ok=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Voxa Vision media worker")
    parser.add_argument("--once", action="store_true", help="Process at most one queued job")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    args = parser.parse_args()

    initialize_database()
    recover_interrupted_jobs()
    if args.once:
        run_worker_once()
        return

    while True:
        if not run_worker_once():
            time.sleep(max(0.2, args.poll_interval))


if __name__ == "__main__":
    main()
