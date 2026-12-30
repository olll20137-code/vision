# Voxa Vision

Voxa Vision is an evidence-first video research backend built as one multilingual processing core with modular media-analysis stages.

## Current capabilities

- Accept a Wikimedia Commons File: page and queue a public-media retrieval attempt through the official Commons API.
- Accept direct HTTPS audio/video file URLs with recognized extensions; validate DNS targets and every redirect, require an audio/video or generic binary response type, and enforce the configured streaming byte limit.
- Accept supported YouTube, TikTok, Instagram, X, and Twitch URLs for source assessment only; URL recognition does not imply media access.
- Accept user-provided media files through the upload API.
- Persist job state and processing results in SQLite.
- Queue uploaded media for a separate worker process and recover interrupted jobs.
- Inspect authorized local media with ffprobe.
- Extract bounded, timestamped video frames and mono 16 kHz WAV audio with FFmpeg.
- Extract embedded text subtitle streams to separate SRT files, preserving stream index, codec, language, and title metadata; parse each cue into an independent segment with start/end timestamps and text.
- Report unsupported bitmap subtitle codecs instead of silently dropping them.
- Transcribe local audio in English, Russian, or Thai using a shared Whisper adapter.
- Return phrase-level ASR timestamps and an extracted-frame manifest.
- Compare embedded subtitle cues against overlapping ASR segments by timestamp, reporting exact normalized text matches, text differences, missing ASR overlap, and language mismatches.
- Measure audio RMS levels, low-energy intervals, pauses, and approximate ASR-text speech rate (with Thai word-rate estimation deliberately withheld); estimate a timestamped fundamental-frequency (F0) contour using local autocorrelation; run optional local speaker diarization through NVIDIA NeMo-Speech.cpp when its CLI is installed.
- Optionally analyze sampled frames locally with Microsoft's Florence-2 for detailed frame captions and object detections, keeping per-frame timestamps and errors.
- Optionally run local Tesseract OCR on sampled frames to detect text burned into the video image (titles, signs, labels, and captions), retaining frame timestamps and confidence. OCR is a separate evidence source from embedded subtitles and ASR.
- Compare object detections across consecutive sampled frames, associate same-label boxes conservatively by intersection-over-union (IoU), and record first-seen, appeared, changed-box, and no-longer-detected-in-sample events.
- Detect candidate scene/shot boundaries with FFmpeg's frame-difference score filter and add timestamped cut candidates to the evidence timeline. Adaptive frame sampling reserves roughly half the frame budget for baseline samples distributed across the clip and uses remaining capacity for selected samples around candidate cuts; the total frame cap is always respected. Cut candidates are not semantic event labels.
- Assemble ASR segments, embedded subtitle cues, OCR observations, speaker turns, frame observations, sampled-frame changes, pauses, and pitch measurements into one timestamp-sorted evidence timeline while retaining each item's modality and source.
- Link audio and video evidence by timestamp overlap, with optional near-time tolerance; these links describe temporal coincidence only, not semantic relevance or causation.
- Build merged, bounded context windows around candidate scene cuts and sampled-frame changes, collecting nearby timeline evidence indices and modality labels without asserting semantic relationships.
- Build structured scene-evidence summaries for each context window, separating frame captions and object detections from transcript, speaker, acoustic, and subtitle evidence; summaries preserve truncation warnings and do not claim semantic scene understanding or action recognition.
- Link repeated observations across scene summaries only when they share the same heuristic object-track ID or recording-local diarization speaker ID; same-label objects are not merged, unknown speakers are ignored, and no real-world or cross-file identity is inferred.

## Run locally

Requires Python 3.11 or newer and FFmpeg/ffprobe. The Docker image includes the CPU build of NVIDIA NeMo-Speech.cpp v0.4.0, installed from its official release archive with SHA-256 verification. Its indexed Sortformer diarization model is downloaded on first use and cached in the persistent `/app/data/models/nemo-speech` volume; the first diarization job therefore needs internet access and may take longer. Outside Docker, install the runtime with NVIDIA's official installer (`curl -fsSL https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.sh | sh`). Voxa uses the runtime's default local Sortformer model and RTTM output; current model families support up to four speakers (V2) or eight (V3). Speaker labels are recording-local, not real-world identities. If the runtime is unavailable, diarization is reported as unavailable without blocking ASR.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,asr,vision,ocr]"
export VOXA_VISION_MODEL=microsoft/Florence-2-base-ft
export VOXA_OCR_LANGUAGES=eng+rus+tha
uvicorn voxa_vision.api:app --reload
```

Open `http://127.0.0.1:8000/` in a browser to use the built-in interface. Submit either one media file or one supported video URL, and choose English, Russian, or Thai. File uploads enter the local processing queue. Wikimedia Commons File: URLs can be acquired through the official Commons API. Direct HTTPS media-file URLs (for example, `.mp4`, `.webm`, `.mp3`, or `.wav`) are queued for guarded retrieval; the actual response type and bytes are verified during download. YouTube and other recognized platform-page URLs remain `awaiting_media_access` until you provide an authorized media file. The interface polls job status and exposes the evidence JSON download when processing completes. You can create a research session, reopen a saved session from the session selector, attach existing job IDs, remove a job link from a session without deleting the original job or media, and view the session's completed clips and pending jobs. The saved-session list shows completed and total job counts. When a session is active, new jobs are automatically attached to it. Each clip remains an independent evidence source; session grouping does not perform cross-video identity matching. If `VOXA_VISION_API_KEY` is set, enter that key in the interface; it is held only in the page and sent in request headers. In another terminal, start the worker with `voxa-worker`. Use `voxa-worker --once` to process at most one queued job. Run one worker process per SQLite database.

## Run with Docker

Docker Compose runs the API and the background worker together in one container, with a persistent volume for the SQLite database and job data. This is the simplest deployment path when Docker is available on a computer or server; it does not make the service run on the phone by itself.

Install Docker Engine with the Compose plugin (or Docker Desktop), then run:

```bash
cp .env.example .env
```

Edit `.env` and replace `VOXA_VISION_API_KEY` with a long random secret. The example also enables local Florence-2 frame analysis with `VOXA_VISION_MODEL=microsoft/Florence-2-base-ft`; the model weights are downloaded on first processing and require additional disk, memory, and startup time. You can override the model setting or leave it blank to disable visual inference. The Docker image also includes Tesseract with English, Russian, and Thai language data. OCR remains disabled unless `VOXA_OCR_LANGUAGES` is set (for example, `eng+rus+tha`); it can be left unset to avoid the additional processing cost. Do not publish or commit the `.env` file. Then build and start Voxa:

```bash
docker compose up --build -d
```

Open `http://localhost:8000/` on the host, or use `http://<computer-LAN-address>:8000/` from a phone on the same trusted Wi-Fi network. Enter the API key in the browser page. To inspect startup logs, run `docker compose logs -f`; to stop the service, run `docker compose down`. Job data remains in the named Docker volume when the container is stopped or rebuilt. Back up that volume before removing it.

Do not expose port 8000 directly to the public internet. For remote access, put Voxa behind HTTPS and a properly configured access gateway; the API key is an additional application check, not a replacement for transport security. Free notebook sessions and temporary tunnels can be useful for experiments but are not reliable always-on hosting.

## Inspecting a moment by timestamp

The analysis result includes the probed media duration. Moment inspection rejects timestamps beyond that duration instead of returning a misleading empty interval. The browser interface also rejects blank timestamp and radius fields.

For a completed job, `GET /v1/jobs/{job_id}/context?at_seconds=12.5&radius_seconds=5` returns timeline records overlapping the requested time window, plus frame indices that can be opened through the existing authenticated frame endpoint. The radius defaults to five seconds and is limited to 0–60 seconds. Results are paginated with `offset` (default 0) and `limit` (default 500, maximum 5000); `evidence_count` is the total matching count, `returned_count` is the page size, and `has_more` indicates whether another page is available. The browser interface exposes a “Load more evidence” control so dense windows can be reviewed without returning every record in one response. `GET /v1/jobs/{job_id}/moments` lists candidate windows created around sampled-frame changes and candidate scene cuts, with their time ranges and evidence counts. The browser's “Find detected moments” control lets the user jump directly to a candidate region and inspect its nearby evidence. These are navigation aids, not confirmed semantic scenes or action labels. This is timestamp-based retrieval only: temporal proximity does not establish semantic relevance, speaker identity, causation, or continuous visual activity.

## API

- `GET /health`
- `POST /v1/jobs` accepts JSON with `url` and optional `language` (`en`, `ru`, or `th`, default `en`): Wikimedia Commons File: pages and direct HTTPS audio/video file URLs are queued for guarded acquisition. Recognized platform-page URLs create source-assessment jobs only.
- `POST /v1/uploads` accepts multipart fields `file` and `language` (`en`, `ru`, or `th`).
- `GET /v1/jobs/{job_id}` returns the latest status and metadata, including analysis results when completed.
- `GET /v1/jobs/{job_id}/evidence` returns a portable, ChatGPT-facing evidence handoff after processing completes, keeping modalities separate and carrying explicit interpretation limits, including bounded context windows around visual-change anchors and structured, modality-separated scene-evidence summaries. `GET /v1/jobs/{job_id}/frames/{frame_index}` serves one successfully analyzed source frame for authenticated review and rejects paths outside that job's result directory. The browser session comparison view loads these source frames as previews for returned visual candidates, using the configured API key header rather than exposing filesystem paths.
- `GET /v1/jobs/{job_id}/evidence/download` returns the same handoff as a UTF-8 JSON file attachment (`voxa-evidence-<job_id>.json`) for saving or sharing.
- `GET /v1/sessions` lists saved research sessions with job counts.
- `PATCH /v1/sessions/{session_id} renames a saved research session without changing its attached jobs.

POST /v1/sessions` creates a multi-video research session; `POST /v1/sessions/{session_id}/jobs/{job_id}/evidence returns evidence for one completed clip, provided it is attached to the session. The browser UI exposes a per-clip evidence view, so a user can inspect one video without opening the entire session package.

/v1/sessions/{session_id}/jobs/{job_id}` attaches or re-attaches an existing job; `DELETE /v1/sessions/{session_id}/jobs/{job_id}` removes only its link from the session and preserves the original job and media; `GET /v1/sessions/{session_id}/evidence` returns completed clip evidence and separately lists pending jobs. `GET /v1/sessions/{session_id}/comparison` builds a cross-clip transcript index and reports exact normalized phrases repeated in multiple clips, while preserving each clip's independent timestamp namespace and language. It also surfaces same-language lexical context candidates when segments share a three-word phrase and sufficient token overlap; these are retrieval hints, not semantic or event matches. The same comparison endpoint indexes successfully analyzed frame-level object detections across clips by normalized category label, preserving each source frame's timestamp, caption, bounding box, and clip ID. These visual matches are category-level retrieval candidates only and never claim that two clips contain the same physical object or person; frame and clip timestamps remain local. The endpoint also returns lexical scene-caption overlap candidates from successfully analyzed frames, preserving both captions and timestamps; shared words are only retrieval hints and do not establish that two frames show the same scene or event. `GET /v1/sessions/{session_id}/evidence/download` downloads the same session handoff as a UTF-8 JSON attachment.

The default upload limit is 500 MiB. Configure it with `VOXA_MAX_UPLOAD_BYTES`; upload and result directories can be changed with `VOXA_UPLOAD_DIR` and `VOXA_RESULT_DIR`.

## Evidence policy

ASR transcript and embedded subtitle tracks are separate evidence sources. Voxa must not merge, overwrite, or silently prefer one over the other. Subtitle extraction currently converts supported text-based tracks (SubRip/SRT, ASS/SSA, WebVTT, MOV_TEXT, and text) to SRT while preserving each track's source metadata, then parses cues into independent timestamped segments. Malformed or empty cues are skipped; the original extracted SRT remains available. Bitmap subtitle formats are reported as unsupported. Each cue is compared only with ASR segments that overlap its time range. The comparison reports normalized exact text matches, textual differences, missing ASR overlap, or known language mismatches. Similarity is a string-level diagnostic, not a semantic score; it does not establish whether subtitles are accurate translations or whether either source is correct.

The optional OCR stage uses the local Tesseract executable on sampled frames and is enabled only when `VOXA_OCR_LANGUAGES` is set to one or more of `eng`, `rus`, or `tha`. Its timestamped `on_screen_text_ocr` observations remain separate from embedded subtitle cues and ASR. OCR can omit or misread text and does not prove that text is spoken, accurate, or continuously visible. The optional vision stage uses Microsoft's Florence-2 base fine-tuned model (0.23B parameters, MIT license) to produce a detailed caption and object detections for each sampled frame. It is disabled unless `VOXA_VISION_MODEL` is explicitly set; the model and dependencies are loaded locally. Each observation is tied to its frame timestamp. Cross-frame box association is only a heuristic. A changed bounding box does not prove object motion, and an object not detected in a later sample is not proof that it left the scene. Sparse frame sampling does not establish continuous action or events between sampled frames. Acoustic measurements report signal-level RMS, low-energy intervals, pauses, and cautious ASR-text rate estimates. The prosody stage estimates fundamental frequency (F0) and periodicity over short windows; this is an acoustic contour only, not an emotion, identity, or intent inference. Thai whitespace-based word-rate estimates are withheld because whitespace does not reliably separate Thai words. Actual speaker diarization is wired as a local optional stage through the NVIDIA NeMo-Speech.cpp CLI. The Docker image bundles the verified CPU runtime; its default indexed Sortformer model downloads on first use and is cached in the persistent `/app/data/models/nemo-speech` volume. Outside Docker, install NeMo-Speech.cpp separately. Voxa reports `unavailable` rather than inventing speaker labels when the runtime is absent or fails. Voxa parses the runtime's RTTM output and maps turns to ASR segments. Speaker IDs are recording-local labels, not real-world identities. Voxa groups sampled-object changes into per-track temporal evidence sequences, preserving frame indices and missed-detection samples. These bundles are not action labels and do not establish continuous presence or movement. True cross-frame action/event recognition, remote acquisition beyond the supported Commons adapter, and automatic ChatGPT-facing result delivery remain future modules. FFmpeg scene-cut candidates are heuristic edit-boundary hints only. Audio/video temporal alignment is available as timestamp-only links; it does not infer semantic correspondence or causation. Scene evidence summaries are structured evidence collections, not generated scene narratives. Recurring-entity links reuse exact heuristic object-track IDs and diarization speaker IDs across summaries in the same recording only. Matching object labels alone do not create a link, and neither track nor speaker labels establish real-world identity or identity across files. Research sessions group multiple media jobs but deliberately keep each clip as an independent evidence source; no cross-video identity matching is performed. Future findings must include timestamps, modality, supporting evidence, and confidence. If only a transcript is available, Voxa must not describe visual behavior as observed.

Wikimedia Commons acquisition uses the official MediaWiki API and accepts downloads only from upload.wikimedia.org over HTTPS. Direct media acquisition requires HTTPS and a recognized file extension, checks all DNS answers for non-public addresses before each request and redirect, rejects redirects to non-HTTPS or non-public targets, accepts only audio/video or generic binary response types, and streams under VOXA_MAX_UPLOAD_BYTES. DNS checks alone cannot fully eliminate a DNS-rebinding race; production deployments must also restrict outbound network access at the host/container firewall to public destinations.

Visual observations in a research-session comparison also include a bounded `temporal_context` from the same source clip: nearby ASR segments, diarization turns, low-energy intervals, pitch measurements, and embedded subtitles within three seconds of the sampled frame. Each context item retains its evidence type, timeline index, source reference, and timestamp delta. Context is capped at 12 records per observation and reports truncation. This is timestamp proximity only; it does not establish that a speaker refers to a visible object, that a visible person is speaking, or that any two observations are causally related.
