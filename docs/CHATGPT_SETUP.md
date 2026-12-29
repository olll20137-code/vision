# Connect Voxa Vision to ChatGPT

## Intended user experience

The target workflow is: the user sends a video URL in ChatGPT; a connected Voxa integration submits it to the Voxa backend; Voxa acquires and analyzes accessible media; ChatGPT retrieves the timestamped evidence package and performs the requested interpretation.

## Current ChatGPT integration route

Do not configure a new Custom GPT Action for this project. OpenAI has retired Custom GPTs on the standard schedule effective December 11, 2026. The current integration work must use the supported plugin/app connection workflow available in ChatGPT.

The Plugin Creator connection is required to continue creating the ChatGPT-side integration. Once connected, use it to build a Voxa plugin that exposes only the operations needed for this workflow:
- submit a media URL and language;
- read a job's status;
- retrieve a completed evidence package.

The plugin must not expose arbitrary filesystem access, raw server administration, or unrestricted outbound URL fetching.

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

A connected ChatGPT plugin does not itself provide hosting. Public HTTPS deployment and a running worker are required first.
