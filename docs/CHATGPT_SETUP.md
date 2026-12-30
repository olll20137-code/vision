# Connect Voxa Vision to ChatGPT

## Intended user experience

The target workflow is: the user sends a video URL in ChatGPT; a connected Voxa integration submits it to the Voxa backend; Voxa acquires and analyzes accessible media; ChatGPT retrieves the timestamped evidence package and performs the requested interpretation.

## ChatGPT integration

Voxa now exposes a Streamable HTTP MCP endpoint at `/mcp`. It provides only three narrow tools: submit a media URL and language, read a job's status, and retrieve a completed evidence package. It does not expose filesystem access, server administration, or arbitrary URL fetching.

The endpoint requires a dedicated bearer credential configured as `VOXA_MCP_API_KEY`. In a private Plugin Creator package, declare the remote server with `extensions.com.openai.auth.type = "api_key"` and `headerScheme = "bearer"`; enter the credential through the host's connection flow. Never put the actual key in `mcp.json`, source control, or the plugin archive.

Example remote MCP entry (replace the URL only after a public HTTPS deployment exists):

```json
{
  "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
  "mcpServers": {
    "voxa": {
      "type": "streamable-http",
      "url": "https://YOUR-VOXA-HOST/mcp",
      "extensions": {
        "com.openai": {
          "auth": {
            "type": "api_key",
            "headerScheme": "bearer"
          }
        }
      }
    }
  }
}
```

The MCP endpoint is implemented in `voxa_vision/mcp_tools.py` and mounted into the existing FastAPI application. The API starts the MCP session manager in its lifespan. Set `VOXA_MCP_ALLOWED_HOSTS` to the exact public Render hostname (host only, no scheme or path) before deployment.

## Voxa backend prerequisites

Voxa must run continuously on a machine or server reachable by ChatGPT over public HTTPS. A local address such as `localhost`, a phone-only address, or a private Wi-Fi address cannot be used by a remote ChatGPT integration.

Do not expose port 8000 directly to the public internet. Put the service behind an HTTPS reverse proxy or access gateway, configure a strong `VOXA_VISION_API_KEY`, and keep the database and media directory on persistent storage. The API authenticates protected endpoints with the `x-api-key` header.

The Docker deployment starts the API and worker together. The worker must remain running for queued jobs to complete. See the main README for Docker instructions.

## Media-source limitations

Current URL acquisition is deliberately limited:
- Wikimedia Commons File pages and direct HTTPS audio/video file URLs with recognized media extensions can be queued for acquisition.
- YouTube, TikTok, Instagram, X, Twitch, and other recognized platform-page URLs may be classified, but classification is not media access. If Voxa returns `awaiting_media_access`, the integration must not claim that the video was downloaded or analyzed.
- Until a permitted platform-specific acquisition adapter exists, inaccessible page URLs require the user to provide an accessible direct media URL or upload the media through the Voxa interface.

## Required interaction behavior

After submitting a URL, preserve the returned `job_id` and check the job status. Do not claim processing is complete while the job is queued or processing. Retrieve evidence only after the status is completed. Report failed and awaiting-media-access states honestly.

When analyzing the returned package, preserve timestamps and distinguish ASR transcript, embedded subtitles, OCR text, visual model observations, speaker diarization, and acoustic features. Do not present temporal proximity as proof of semantic relation or causation. Do not infer real-world identity, emotion, intent, or continuous motion from the supplied features. State missing evidence and uncertainty.

## First live test

Use a short public MP4/WebM URL hosted over HTTPS, or a Wikimedia Commons File page. Confirm that Voxa reaches completed, then confirm that the ChatGPT integration receives the evidence package and produces a timestamp-grounded analysis.

A connected ChatGPT plugin does not itself provide hosting. Public HTTPS deployment and a running worker are required first. The current full Docker image includes CPU PyTorch, Florence-2, OCR, and NeMo-Speech.cpp; do not assume it fits a 512 MiB free web instance. Render free services also have ephemeral filesystems, no persistent disks, and may spin down after inactivity. Do not deploy the full worker to a free instance and describe it as reliable. Use paid compute only after the user explicitly approves the cost, or design and validate a separate zero-cost/ephemeral test architecture.

## Neon PostgreSQL storage

Voxa uses SQLite for local development and tests. Set `VOXA_DATABASE_URL` on the deployed API/worker service to switch the shared job queue and evidence metadata to Neon PostgreSQL. Use the Neon pooled connection string for normal application traffic (the hostname contains `-pooler`). Keep the value in the hosting provider's secret environment settings; never commit it to Git or include it in the Plugin Creator package.

The database schema is initialized automatically by the application. Completed evidence is stored as structured JSON in `jobs.metadata_json`. Source media, extracted audio, subtitles and sampled frame files are temporary processing artifacts and are removed after a job finishes; only structured result metadata remains in PostgreSQL. The source URL and job metadata remain available to identify and retrieve the result by its UUID job ID.

For a deployment, set the same `VOXA_DATABASE_URL` on every API/worker process that shares the queue. Local tests continue to use `VOXA_VISION_DB_PATH` when `VOXA_DATABASE_URL` is not set.
