# Connect Voxa Vision to ChatGPT

This guide configures a custom GPT Action so a user can send a supported media URL in ChatGPT, have Voxa process it, and receive the evidence package for analysis.

## What this integration does

ChatGPT calls the Voxa API to submit a URL, checks the job state, and retrieves the evidence package after completion. Voxa performs media acquisition and processing; ChatGPT interprets the returned evidence.

Current URL acquisition is deliberately limited:
- Wikimedia Commons File pages and direct HTTPS audio/video file URLs with recognized media extensions can be queued for acquisition.
- YouTube, TikTok, Instagram, X, Twitch, and other recognized platform-page URLs may be classified, but classification is not media access. If Voxa returns `awaiting_media_access`, ChatGPT must not claim that the video was downloaded or analyzed.
- For unsupported page URLs, the media file must be supplied through a separate upload path until a permitted platform-specific acquisition adapter is implemented.

## Deployment prerequisites

Voxa must be running continuously on a machine or server reachable by ChatGPT over public HTTPS. A local address such as `localhost`, a phone-only address, or a private Wi-Fi address cannot be used by a remote GPT Action.

Do not expose port 8000 directly to the public internet. Put the service behind an HTTPS reverse proxy or access gateway, and configure a strong `VOXA_VISION_API_KEY`. Keep the database and media directory on persistent storage. The API key is sent in the `x-api-key` header.

The Docker deployment starts the API and worker together. The worker must remain running for queued jobs to complete. See the main README for Docker instructions.

## Configure the GPT Action

1. Create or edit a custom GPT in the ChatGPT GPT editor.
2. Open its Actions configuration and add an action by importing `openapi/chatgpt-actions.yaml` from this repository.
3. Replace the placeholder server URL `https://YOUR_PUBLIC_VOXA_HOST` with the exact public HTTPS origin of the deployed Voxa service. Do not include a trailing API path.
4. Configure API-key authentication as a custom header named `x-api-key`, and enter the same secret configured as `VOXA_VISION_API_KEY` on the server.
5. Save the action and run a test with a short, publicly accessible direct media URL.

## Suggested GPT instructions

Use Voxa for video and audio URL analysis when the user provides a link and asks for analysis. First call `submitVideoForVoxaAnalysis` with the exact URL and the requested or clearly inferred language. Keep the returned job_id. Then call `getVoxaJobStatus` until the status is completed, failed, or awaiting_media_access. Do not claim completion while the job is queued or processing. If it is completed, call `getVoxaEvidencePackage` and analyze only the evidence returned by Voxa.

Preserve timestamps and distinguish ASR transcript, embedded subtitles, OCR text, visual model observations, speaker diarization, and acoustic features. Do not present temporal proximity as proof of semantic relation or causation. Do not infer real-world identity, emotion, intent, or continuous motion from the supplied features. State missing evidence and uncertainty. If status is failed, report the failure without inventing results. If status is awaiting_media_access, explain that Voxa could not retrieve the media from that page URL and ask the user to provide an accessible media file or a supported direct media URL.

## First live test

Use a short public MP4/WebM URL hosted over HTTPS, or a Wikimedia Commons File page. Confirm that the job reaches completed, then confirm that ChatGPT receives the evidence package and produces a timestamp-grounded analysis.

A successful Action configuration does not itself provide hosting. The public HTTPS deployment and worker must be running first.
