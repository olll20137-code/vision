# Voxa Vision

Voxa Vision is an evidence-first video research backend. The initial Core 0.1 release establishes a safe job API and source-capability classification. It does **not** download videos, bypass platform controls, or claim to have analyzed media.

## Core 0.1 scope

- Accept a video URL and create a durable analysis job.
- Identify supported source platforms.
- Report what kind of access is still required before media analysis can begin.
- Persist job state in SQLite.
- Expose a small FastAPI interface and health endpoint.

Actual media acquisition and model inference are intentionally deferred until a lawful, reliable, zero-cost execution path is verified.

## Run locally

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn voxa_vision.api:app --reload
```

On Windows, activate the virtual environment with `.venv\\Scripts\\activate`.

## API

- `GET /health`
- `POST /v1/jobs` with JSON: `{"url":"https://www.youtube.com/watch?v=..."}`
- `GET /v1/jobs/{job_id}`

The API returns a source capability assessment, not a transcript or video analysis.

## Configuration

- `VOXA_VISION_DB_PATH`: SQLite database path (default: `./data/voxa_vision.sqlite3`).
- `VOXA_VISION_API_KEY`: optional API key. If set, clients must send `X-API-Key`.

## Safety and evidence policy

Voxa Vision must distinguish observed evidence from interpretation. Any future event-level finding should include timestamps, modality, supporting evidence, and confidence. If only a transcript is available, the system must not describe visual behavior as observed.

Platform access must use permitted APIs, user-provided files, or other authorized methods. A public video URL alone is not proof that its audio/video bytes or captions are accessible.
