# YouTube transcript agent

Fetches the public caption track for YouTube videos you name, saves each one as text and JSON, and can hand a plain-language task to Grok.

It reads captions that are already on the video. It does not download video or audio or log in. If YouTube refuses this network, it asks a public Invidious instance for the caption text only. Captions belong to their creators. Keep what you save for your own use, and follow YouTube's terms.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Optional, in a `.env` file or your shell:

```bash
export XAI_API_KEY="..."          # only for plain-language tasks and summaries
```

See `.env.example`.

## Fetch captions

```bash
.venv/bin/python -m ytagent "https://www.youtube.com/watch?v=VIDEO_ID"
.venv/bin/python -m ytagent VIDEO_ID --lang en --lang es
.venv/bin/python -m ytagent --file urls.txt --out transcripts --limit 20
.venv/bin/python -m ytagent "https://www.youtube.com/playlist?list=PLAYLIST_ID" --limit 10
```

One video per line in the file. Blank lines and `#` comments are ignored.

`--lang any` uses a human-written track when one exists, otherwise the first track YouTube offers. The default is English.

A second run skips videos that already have a saved file. Pass `--force` to fetch them again. The agent waits 1.5 seconds between videos. If YouTube blocks a request, it stops the rest of the batch.

Each video is written to:

- `transcripts/VIDEO_ID.txt` with timestamps
- `transcripts/VIDEO_ID.json` with the segments, language, and source

`--print` writes the full text to the terminal. `--json` prints a report. `--dry-run` only parses URLs.

## Ask for the captions in a sentence

Without an API key, a sentence that contains a URL is fetched the same way as a direct URL:

```bash
.venv/bin/python -m ytagent "Get the captions for https://youtu.be/VIDEO_ID"
```

With `XAI_API_KEY` set, that sentence goes to Grok (`grok-4.7`). The model can resolve links, list caption languages, and fetch. It only summarizes when you ask it to, and the summary comes from the fetched text.

```bash
export XAI_API_KEY="..."
.venv/bin/python -m ytagent "Fetch https://youtu.be/VIDEO_ID and summarize the main points"
```

## When YouTube refuses the request

YouTube often refuses caption requests from cloud and datacenter networks. The agent then tries a few public Invidious caption APIs. If those are empty too, it stops. You can also point it at an https transcript API you control:

```bash
export YOUTUBE_TRANSCRIPT_ENDPOINT="https://example.com/v1/transcript"
export YOUTUBE_TRANSCRIPT_API_KEY="..."
```

The endpoint receives `video_id`, `video_url`, and `lang`, and returns JSON:

```json
{
  "title": "Video title",
  "language_code": "en",
  "is_generated": false,
  "segments": [{"text": "Hello there.", "start": 0.0, "duration": 1.2}]
}
```

Age-restricted videos, videos with captions turned off, and unavailable videos have no public track to read.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

`tests/test_live.py` calls YouTube only when `YTAGENT_LIVE=1`.
