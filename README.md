# Voxa Vision

Voxa Vision is an evidence-first video research backend. Core 0.1 establishes a safe job API and source-capability classification. The multilingual local-media processing path is being added incrementally.

## Current capabilities

- Accept a video URL and create a durable analysis job.
- Identify supported source platforms and report whether an authorized media path is still required.
- Persist job state in SQLite.
- Inspect authorized local media with ffprobe.
- Extract bounded, timestamped video frames and mono 16 kHz WAV audio with FFmpeg.
- Transcribe local audio in English, Russian, or Thai using a shared Whisper adapter.
- Return phrase-level timestamps and a frame manifest for later visual analysis.

The local-media processing path does not download remote videos. A public URL alone does not prove that media bytes or captions are accessible. Remote acquisition and the public job-worker integration remain separate milestones.

## Run locally

Requires Python 3.11 or newer and FFmpeg/ffprobe.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,asr]"
uvicorn voxa_vision.api:app --reload
```

## Local processing API (Python)

The first processing milestone is exposed as a Python service while the safe job API is retained:

```python
from voxa_vision.analysis import analyze_local_media

result = analyze_local_media(
    "authorized-video.mp4",
    "./work/video-001",
    language="en",  # "en", "ru", or "th"
)
```

Set `VOXA_ASR_MODEL` to override the default `openai/whisper-tiny` model. The model is loaded lazily and cached within the process. CUDA is used when available; otherwise processing runs on CPU.

## API

- `GET /health`
- `POST /v1/jobs` with JSON: `{"url":"https://www.youtube.com/watch?v=..."}`
- `GET /v1/jobs/{job_id}`

The URL job API currently reports source access requirements; it does not claim to have downloaded or analyzed the video. The local-media analysis function is the first executable media-processing path.

## Evidence policy

Voxa Vision must distinguish observed evidence from interpretation. Extracted frames are not visual findings. Any future event-level finding must include timestamps, modality, supporting evidence, and confidence. If only a transcript is available, the system must not describe visual behavior as observed.

Platform access must use permitted APIs, user-provided files, or other authorized methods.
