# Voxa Vision

Voxa Vision is an evidence-first video research backend built as one multilingual processing core with modular media-analysis stages.

## Current capabilities

- Accept a Wikimedia Commons File: page and queue an attempted public-media retrieval through the official Commons API. The job is not marked accessible until acquisition is actually completed.
- Accept supported YouTube, TikTok, Instagram, X, and Twitch URLs for source assessment only; URL recognition does not imply media access.
- Accept user-provided media files through the upload API.
- Persist job state and processing results in SQLite.
- Queue uploaded media for a separate worker process.
- Recover jobs left in the processing state after a worker restart.
- Inspect authorized local media with ffprobe.
- Extract bounded, timestamped video frames and mono 16 kHz WAV audio with FFmpeg.
- Transcribe local audio in English, Russian, or Thai using a shared Whisper adapter.
- Return phrase-level timestamps and an extracted-frame manifest.

## Run locally

Requires Python 3.11 or newer and FFmpeg/ffprobe.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,asr]"
uvicorn voxa_vision.api:app --reload
```

In another terminal, start the worker:

```bash
voxa-worker
```

The worker polls the SQLite queue and processes uploaded media. Use `voxa-worker --once` to process at most one queued job. Run one worker process per database; SQLite is the lightweight queue backend for this stage.

## API

- `GET /health`
- `POST /v1/jobs` with JSON: `{"url":"https://commons.wikimedia.org/wiki/File:Example.webm"}` queues a Wikimedia Commons acquisition attempt. Other supported platform URLs create source-assessment jobs only.
- `POST /v1/uploads` accepts multipart fields `file` and `language` (`en`, `ru`, or `th`). It stores the file and adds a job to the queue.
- `GET /v1/jobs/{job_id}` returns the latest status and metadata, including the analysis result when completed.

Example upload:

```bash
curl -X POST http://localhost:8000/v1/uploads \
  -F "language=en" \
  -F "file=@authorized-video.mp4"
```

The default upload limit is 500 MiB. Configure it with `VOXA_MAX_UPLOAD_BYTES`; upload and result directories can be changed with `VOXA_UPLOAD_DIR` and `VOXA_RESULT_DIR`.

## Processing pipeline

The current worker runs local media probing, extracts audio and timestamped frames, and performs multilingual ASR. Set `VOXA_ASR_MODEL` to override the default `openai/whisper-tiny` model. The model is loaded lazily and cached within the worker process. CUDA is used when available; otherwise processing runs on CPU.

## Evidence policy and next modules

Extracted frames are not visual findings. Visual understanding, speaker diarization, audio/video synchronization, remote media acquisition, and ChatGPT-facing result delivery are not implemented yet. Future event-level findings must include timestamps, modality, supporting evidence, and confidence. If only a transcript is available, Voxa must not describe visual behavior as observed.

Wikimedia Commons acquisition uses the official MediaWiki API to resolve the public file URL and accepts downloads only from upload.wikimedia.org over HTTPS. Downloads are bounded by VOXA_MAX_UPLOAD_BYTES. Other platform URLs remain assessment-only until a permitted acquisition adapter is implemented.
