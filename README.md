# Voxa Vision

Voxa Vision is an evidence-first video research backend. It is being built as one multilingual processing core, with an API job lifecycle and modular media-analysis stages.

## Current capabilities

- Accept a supported video URL and create a source-assessment job. URL recognition does not imply media access.
- Accept user-provided media files through the upload API.
- Persist job state and processing results in SQLite.
- Inspect authorized local media with ffprobe.
- Extract bounded, timestamped video frames and mono 16 kHz WAV audio with FFmpeg.
- Transcribe local audio in English, Russian, or Thai using a shared Whisper adapter.
- Return phrase-level timestamps and an extracted-frame manifest.
- Track upload jobs through queued, processing, completed, or failed states.

The upload endpoint currently processes files in the API process using FastAPI background tasks. This is a functional first integration, not yet a restart-safe distributed queue. A separate worker and durable queue are planned next. The API does not yet download media from third-party platforms.

## Run locally

Requires Python 3.11 or newer and FFmpeg/ffprobe.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,asr]"
uvicorn voxa_vision.api:app --reload
```

## API

- `GET /health`
- `POST /v1/jobs` with JSON: `{"url":"https://www.youtube.com/watch?v=..."}` creates a source-assessment job.
- `POST /v1/uploads` accepts multipart fields `file` and `language` (`en`, `ru`, or `th`). It returns a job ID and starts local media analysis.
- `GET /v1/jobs/{job_id}` returns the latest status and metadata, including the analysis result when completed.

Example upload:

```bash
curl -X POST http://localhost:8000/v1/uploads \
  -F "language=en" \
  -F "file=@authorized-video.mp4"
```

The default upload limit is 500 MiB. Configure it with `VOXA_MAX_UPLOAD_BYTES`; upload and result directories can be changed with `VOXA_UPLOAD_DIR` and `VOXA_RESULT_DIR`.

## Local processing API (Python)

```python
from voxa_vision.analysis import analyze_local_media

result = analyze_local_media(
    "authorized-video.mp4",
    "./work/video-001",
    language="en",
)
```

Set `VOXA_ASR_MODEL` to override the default `openai/whisper-tiny` model. The model is loaded lazily and cached within the process. CUDA is used when available; otherwise processing runs on CPU.

## Evidence policy and limitations

Extracted frames are not visual findings. Visual understanding, speaker diarization, audio/video synchronization, remote media acquisition, and a restart-safe worker queue are not implemented yet. Future event-level findings must include timestamps, modality, supporting evidence, and confidence. If only a transcript is available, Voxa must not describe visual behavior as observed.

Platform access must use permitted APIs, user-provided files, or other authorized methods.
