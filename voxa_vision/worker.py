"""Durable SQLite-backed media processing worker."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from .acquisition import download_commons_media, download_direct_media, download_tiktok_media, download_youtube_media
from .evidence_package import build_evidence_package
from .analysis import analyze_local_media
from .storage import claim_next_job, heartbeat_job, initialize_database, recover_interrupted_jobs, update_job


def _strip_local_paths(value):
    """Remove local filesystem references before exporting results to D1."""
    if isinstance(value, dict):
        return {
            key: _strip_local_paths(item)
            for key, item in value.items()
            if key not in {"path", "result_dir", "media_path"}
            and not key.endswith("_path")
        }
    if isinstance(value, list):
        return [_strip_local_paths(item) for item in value]
    return value


def _split_utf8(text: str, max_bytes: int = 150_000) -> list[str]:
    """Split JSON text without breaking UTF-8 characters or D1 row limits."""
    chunks: list[str] = []
    current: list[str] = []
    current_bytes = 0
    for char in text:
        char_bytes = len(char.encode("utf-8"))
        if current and current_bytes + char_bytes > max_bytes:
            chunks.append("".join(current))
            current = []
            current_bytes = 0
        current.append(char)
        current_bytes += char_bytes
    if current:
        chunks.append("".join(current))
    return chunks or ["{}"]


def _post_d1_json(url: str, api_key: str, payload: dict) -> dict:
    """POST one authenticated JSON request to the Cloudflare D1 gateway."""
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
        if response.status >= 300:
            raise RuntimeError(f"D1 gateway returned HTTP {response.status}")
    result = json.loads(body.decode("utf-8"))
    if not isinstance(result, dict) or result.get("ok") is False or result.get("error"):
        raise RuntimeError(f"D1 gateway rejected the request: {result}")
    return result


def _sync_result_to_cloudflare(job: dict, result: dict, language: str) -> dict:
    """Store only the portable final evidence package in Cloudflare D1."""
    base_url = os.getenv("VOXA_D1_API_URL", "").rstrip("/")
    api_key = os.getenv("VOXA_D1_API_KEY", "")
    if not base_url or not api_key:
        return {"status": "not_configured"}

    effective_language = result.get("language") or (result.get("transcript") or {}).get("language") or language
    try:
        package = build_evidence_package({
            "job_id": job["job_id"],
            "source_url": job.get("source_url"),
            "platform": job.get("platform"),
            "metadata": {"language": effective_language, "result": result},
        })
        package = _strip_local_paths(package)
        serialized = json.dumps(package, ensure_ascii=False, separators=(",", ":"))
        chunks = _split_utf8(serialized)

        transcript = result.get("transcript") or {}
        transcript_segments = transcript.get("segments", []) if isinstance(transcript, dict) else []
        timeline = package.get("evidence", {}).get("evidence_timeline", [])
        duration = result.get("duration_seconds")
        summary = (
            f"Duration: {duration}s; transcript segments: {len(transcript_segments)}; "
            f"evidence timeline items: {len(timeline) if isinstance(timeline, list) else 0}"
        )
        _post_d1_json(
            base_url + "/v1/analyses",
            api_key,
            {
                "analysis_id": job["job_id"],
                "voxa_job_id": job["job_id"],
                "language": effective_language,
                "summary": summary,
                "result": {
                    "package_type": package.get("package_type"),
                    "schema_version": package.get("schema_version"),
                    "duration_seconds": duration,
                    "payload_chunks": len(chunks),
                },
            },
        )

        for index, chunk in enumerate(chunks):
            _post_d1_json(
                base_url + "/v1/analyses/" + job["job_id"] + "/chunks",
                api_key,
                {
                    "chunk_index": index,
                    "chunk_count": len(chunks),
                    "content": chunk,
                },
            )
        return {
            "status": "synced",
            "analysis_id": job["job_id"],
            "payload_chunks": len(chunks),
            "payload_bytes": len(serialized.encode("utf-8")),
        }
    except Exception as exc:
        return {"status": "failed", "error": str(exc)[:500]}


def _record_stage(job: dict, metadata: dict, stage: str, **details) -> None:
    """Persist a safe processing checkpoint and emit an operational log line."""
    metadata["stage"] = stage
    metadata.update(details)
    update_job(job["job_id"], status="processing", metadata=metadata)
    safe_details = " ".join(
        f"{key}={value}" for key, value in details.items()
        if key in {"duration_seconds", "error", "timeline_items", "scene_summaries", "reason"}
    )
    print(f"Voxa job {job['job_id']}: stage={stage} {safe_details}".rstrip(), flush=True)


def run_worker_once() -> bool:
    """Process one queued upload or supported public-media acquisition."""
    job = claim_next_job()
    if job is None:
        return False

    metadata = job["metadata"]
    worker_id = metadata.get("worker_id") or f"worker-{os.getpid()}"
    heartbeat_stop = threading.Event()

    def heartbeat_loop() -> None:
        interval = max(5.0, float(os.getenv("VOXA_HEARTBEAT_INTERVAL", "20")))
        while not heartbeat_stop.wait(interval):
            try:
                refreshed = heartbeat_job(
                    job["job_id"], worker_id,
                    datetime.now(timezone.utc).isoformat(),
                )
                if not refreshed:
                    print(f"Voxa job {job['job_id']}: heartbeat lease lost", flush=True)
                    return
            except Exception as exc:
                print(f"Voxa job {job['job_id']}: heartbeat error={str(exc)[:300]}", flush=True)

    heartbeat_thread = threading.Thread(
        target=heartbeat_loop, name=f"voxa-heartbeat-{job['job_id'][:8]}", daemon=True
    )
    heartbeat_thread.start()
    language = metadata.get("language", "auto")
    media_path: Path | None = Path(metadata["media_path"]) if metadata.get("media_path") else None
    d1_sync: dict | None = None
    try:
        _record_stage(job, metadata, "worker_started")
        if media_path is None and job["platform"] == "wikimedia_commons":
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            suffix = Path(urlparse(job["source_url"]).path).suffix.lower()
            if not suffix or len(suffix) > 12 or not suffix[1:].isalnum():
                suffix = ".media"
            media_path = upload_root / f"{job['job_id']}{suffix}"
            _, downloaded_bytes = download_commons_media(
                job["source_url"], media_path,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None and job["platform"] == "youtube":
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            media_path = upload_root / f"{job['job_id']}.media"
            media_path, downloaded_bytes = download_youtube_media(
                job["source_url"], media_path,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None and job["platform"] == "tiktok":
            cobalt_url = os.getenv("VOXA_COBALT_API_URL", "").strip()
            cobalt_key = os.getenv("VOXA_COBALT_API_KEY", "")
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            media_path = upload_root / f"{job['job_id']}.mp4"
            _record_stage(job, metadata, "cobalt_request_started")
            _, downloaded_bytes = download_tiktok_media(
                job["source_url"], media_path,
                api_url=cobalt_url, api_key=cobalt_key,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None and job["platform"] == "direct_media":
            upload_root = Path(os.getenv("VOXA_UPLOAD_DIR", "./data/uploads"))
            suffix = Path(urlparse(job["source_url"]).path).suffix.lower()
            media_path = upload_root / f"{job['job_id']}{suffix}"
            _, downloaded_bytes = download_direct_media(
                job["source_url"], media_path,
                max_bytes=int(os.getenv("VOXA_MAX_UPLOAD_BYTES", str(500 * 1024 * 1024))),
            )
            metadata["upload_bytes"] = downloaded_bytes
        if media_path is None:
            raise RuntimeError("Queued job has no supported media acquisition path.")

        _record_stage(job, metadata, "media_received", media_bytes=metadata.get("upload_bytes"))
        _record_stage(job, metadata, "analysis_started")

        def analysis_progress(stage: str, details: dict) -> None:
            _record_stage(job, metadata, stage, **details)

        result = analyze_local_media(
            media_path,
            Path(metadata["result_dir"]),
            language=language,
            progress_callback=analysis_progress,
        )
        detected_language = result.get("language") or (result.get("transcript") or {}).get("language") or language
        _record_stage(job, metadata, "analysis_completed", detected_language=detected_language)
        _record_stage(job, metadata, "d1_sync_started")
        d1_sync = _sync_result_to_cloudflare(job, result, detected_language)
        _record_stage(job, metadata, "d1_sync_finished", cloudflare_d1=d1_sync)
        if d1_sync.get("status") == "failed":
            print(f"Cloudflare D1 sync failed for job {job['job_id']}: {d1_sync.get('error', 'unknown error')}", flush=True)
            raise RuntimeError(f"Cloudflare D1 sync failed: {d1_sync.get('error', 'unknown error')}")
        if d1_sync.get("status") == "not_configured" and os.getenv("VOXA_DATABASE_URL"):
            raise RuntimeError("Cloudflare D1 sync is required in the deployed Neon-backed worker but is not configured.")
        update_job(
            job["job_id"],
            status="completed",
            metadata={
                "stage": "completed", "language": detected_language,
                "result": result, "cloudflare_d1": d1_sync,
            },
        )
    except Exception as exc:
        error_text = str(exc)[:1000]
        print(f"Voxa job {job['job_id']}: stage=failed error={error_text}", flush=True)
        failure_metadata = {
            "stage": "failed", "language": language,
            "media_acquisition": metadata.get("media_acquisition"),
            "error": error_text,
        }
        if d1_sync is not None:
            failure_metadata["cloudflare_d1"] = d1_sync
        update_job(job["job_id"], status="failed", metadata=failure_metadata)
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=2.0)
        if media_path is not None:
            media_path.unlink(missing_ok=True)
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
        recover_interrupted_jobs()
        if not run_worker_once():
            time.sleep(max(0.2, args.poll_interval))


if __name__ == "__main__":
    main()
