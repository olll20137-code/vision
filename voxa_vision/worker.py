"""Durable SQLite-backed media processing worker."""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse

from .acquisition import download_commons_media, download_direct_media
from .analysis import analyze_local_media
from .storage import claim_next_job, initialize_database, recover_interrupted_jobs, update_job


def run_worker_once() -> bool:
    """Process one queued upload or supported public-media acquisition."""
    job = claim_next_job()
    if job is None:
        return False

    metadata = job["metadata"]
    language = metadata.get("language", "en")
    media_path: Path | None = Path(metadata["media_path"]) if metadata.get("media_path") else None
    try:
        if media_path is None and job["platform"] == "wikimedia_commons":
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            suffix = Path(urlparse(job["source_url"]).path).suffix.lower()
            if not suffix or len(suffix) > 12 or not suffix[1:].isalnum():
                suffix = ".media"
            media_path = upload_root / f"{job['job_id']}{suffix}"
            _, downloaded_bytes = download_commons_media(
                job["source_url"],
                media_path,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None and job["platform"] == "direct_media":
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            suffix = Path(urlparse(job["source_url"]).path).suffix.lower()
            media_path = upload_root / f"{job['job_id']}{suffix}"
            _, downloaded_bytes = download_direct_media(
                job["source_url"],
                media_path,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None:
            raise RuntimeError("Queued job has no supported media acquisition path.")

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
        if media_path is not None:
            media_path.unlink(missing_ok=True)
        # Keep only the final structured result in the database. Frames,
        # extracted audio, subtitles and other intermediate artifacts are temporary.
        result_dir = metadata.get("result_dir")
        if result_dir:
            shutil.rmtree(Path(result_dir), ignore_errors=True)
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
