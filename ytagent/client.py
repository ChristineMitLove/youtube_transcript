"""Read public YouTube caption tracks.

Order, when a step fails for a non-terminal reason:

1. An https transcript endpoint, if the user configured one.
2. youtube-transcript-api, which reads the public caption track.
3. yt-dlp subtitle download, which also reads that public track and skips the video.
4. A public Invidious caption API, caption text only, when the steps above are blocked.

Terminal cases (captions disabled, video unavailable, age restriction, bad id)
stop immediately. A block from YouTube is reported as a block. This client
does not log in, send cookies, or rotate proxies.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from ytagent.clean import (
    looks_rolling,
    normalize_segments,
    segments_from_caption_file,
    segments_from_payload,
    segments_from_vtt,
)
from ytagent.errors import BLOCKED_MESSAGE, TranscriptError
from ytagent.ids import VIDEO_ID, video_id_from_url
from ytagent.store import TranscriptDoc, build_document

# Public Invidious instances. Used only for caption tracks, and only after
# YouTube's own caption endpoints refuse this network. No video streams.
_INVIDIOUS_HOSTS = (
    "https://yt.chocolatemoo53.com",
    "https://inv.nadeko.net",
    "https://invidious.tiekoetter.com",
    "https://invidious.nerdvpn.de",
)

_LIBRARY_BLOCKED = {"RequestBlocked", "IpBlocked", "PoTokenRequired"}
_LIBRARY_TERMINAL = {
    "TranscriptsDisabled": "Captions are disabled for this video.",
    "VideoUnavailable": "This video is unavailable.",
    "VideoUnplayable": "This video is unavailable.",
    "AgeRestricted": "This video is age-restricted. Public caption fetch cannot read it.",
    "InvalidVideoId": "That video id is not valid.",
}


class _Log:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def debug(self, message: str) -> None:
        return None

    def info(self, message: str) -> None:
        return None

    def warning(self, message: str) -> None:
        self.messages.append(str(message))

    def error(self, message: str) -> None:
        self.messages.append(str(message))


def _session():
    from requests import Session

    class TimeoutSession(Session):
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", 30)
            return super().request(*args, **kwargs)

    return TimeoutSession()


def oembed_title(video_id: str) -> str | None:
    if not VIDEO_ID.fullmatch(video_id):
        return None
    query = urlencode(
        {"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"}
    )
    request = Request(
        f"https://www.youtube.com/oembed?{query}",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, json.JSONDecodeError, ValueError):
        return None
    title = payload.get("title") if isinstance(payload, dict) else None
    if isinstance(title, str) and title.strip():
        return title.strip()
    return None


def _language_from_filename(path: Path, languages: list[str]) -> str | None:
    name = path.name
    for code in languages:
        if re.search(rf"\.{re.escape(code)}(?:[.-])", name, re.IGNORECASE):
            return code
    match = re.search(r"\.([A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*)\.(?:json3|vtt)$", name)
    return match.group(1) if match else None


def _generated_flag(info: dict | None, language_code: str | None) -> bool | None:
    if not isinstance(info, dict) or not language_code:
        return None
    base = language_code.split("-")[0].lower()

    def has(bucket: dict) -> bool:
        return any(
            key.lower() == language_code.lower() or key.lower().startswith(base)
            for key in bucket
        )

    subs = info.get("subtitles")
    autos = info.get("automatic_captions")
    manual = has(subs if isinstance(subs, dict) else {})
    automatic = has(autos if isinstance(autos, dict) else {})
    if manual:
        return False
    if automatic:
        return True
    return None


def _short_failure(name: str, exc: BaseException) -> str:
    detail = str(exc).split("\n", 1)[0].strip()
    if not detail or "proxy" in detail.lower() or len(detail) > 180:
        return f"Could not read captions ({name})."
    return detail


def _pick_invidious_track(tracks: list, languages: list[str]) -> dict | None:
    usable = []
    for track in tracks:
        if not isinstance(track, dict):
            continue
        code = track.get("languageCode") or track.get("language_code") or ""
        label = track.get("label") or ""
        url = track.get("url") or ""
        if isinstance(code, str) and code and (label or url):
            usable.append({"language_code": code, "label": str(label), "url": str(url)})
    if not usable:
        return None
    if languages == ["any"]:
        for track in usable:
            if track["language_code"].lower().startswith("en"):
                return track
        return usable[0]
    for language in languages:
        wanted = language.lower()
        for track in usable:
            code = track["language_code"].lower()
            if code == wanted or code.startswith(wanted + "-"):
                return track
    return None


def _open(url: str, timeout: int = 20):
    request = Request(url, headers={"Accept": "*/*", "User-Agent": "ytagent/0.1"})
    return urlopen(request, timeout=timeout)


def _get_json(url: str) -> dict:
    try:
        with _open(url) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, json.JSONDecodeError, ValueError, HTTPError) as exc:
        raise TranscriptError("", "Caption mirror request failed.") from exc
    if not isinstance(payload, dict):
        raise TranscriptError("", "Caption mirror did not return a caption list.")
    return payload


def _get_text(url: str) -> str:
    try:
        with _open(url) as response:
            body = response.read().decode("utf-8", "replace")
    except (OSError, URLError, ValueError, HTTPError) as exc:
        raise TranscriptError("", "Caption mirror request failed.") from exc
    if body.lstrip().startswith("<"):
        raise TranscriptError("", "Caption mirror returned a page instead of captions.")
    return body


class CaptionClient:
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        allow_fallback: bool = True,
    ):
        self.endpoint = endpoint if endpoint is not None else os.environ.get("YOUTUBE_TRANSCRIPT_ENDPOINT") or None
        self.api_key = api_key if api_key is not None else os.environ.get("YOUTUBE_TRANSCRIPT_API_KEY") or None
        self.allow_fallback = allow_fallback
        self._api = None
        if isinstance(self.endpoint, str):
            self.endpoint = self.endpoint.strip() or None
        if self.endpoint:
            parsed = urlparse(self.endpoint)
            if parsed.scheme != "https" or not parsed.netloc:
                raise TranscriptError(
                    "",
                    "YOUTUBE_TRANSCRIPT_ENDPOINT must be an https URL.",
                    terminal=True,
                )

    def list_tracks(self, video_id: str) -> list[dict]:
        if not VIDEO_ID.fullmatch(video_id):
            raise TranscriptError(video_id, "That video id is not valid.", terminal=True)
        try:
            listing = self._library().list(video_id)
        except Exception as exc:
            raise self._from_library_error(video_id, exc) from exc
        tracks = []
        for transcript in listing:
            tracks.append(
                {
                    "language": transcript.language,
                    "language_code": transcript.language_code,
                    "is_generated": bool(transcript.is_generated),
                    "is_translatable": bool(transcript.is_translatable),
                }
            )
        return tracks

    def fetch(self, video_id: str, languages: list[str]) -> TranscriptDoc:
        if not VIDEO_ID.fullmatch(video_id):
            raise TranscriptError(video_id, "That video id is not valid.", terminal=True)
        chosen = self._resolve_languages(video_id, languages)
        last: TranscriptError | None = None

        if self.endpoint:
            try:
                return self._fetch_hosted(video_id, chosen)
            except TranscriptError as exc:
                if exc.terminal:
                    raise
                last = exc

        try:
            return self._fetch_library(video_id, chosen)
        except TranscriptError as exc:
            last = exc
            if exc.terminal or not self.allow_fallback:
                raise

        try:
            return self._fetch_ytdlp(video_id, chosen)
        except TranscriptError as exc:
            last = exc
            if exc.terminal or not self.allow_fallback:
                raise

        try:
            return self._fetch_invidious(video_id, chosen)
        except TranscriptError as exc:
            if last and last.blocked:
                raise TranscriptError(video_id, BLOCKED_MESSAGE, blocked=True) from exc
            raise last if last is not None else exc

    def expand_playlist(self, url: str, limit: int) -> list[str]:
        if limit < 1:
            return []
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:
            raise TranscriptError(url, "Playlist expansion needs yt-dlp installed.") from exc
        options = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": "in_playlist",
            "skip_download": True,
            "playlistend": limit,
            "noplaylist": False,
            "logger": _Log(),
        }
        try:
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=False)
        except Exception as exc:
            raise self._from_ytdlp_error(url, exc) from exc
        ids: list[str] = []
        for entry in (info or {}).get("entries") or []:
            if not isinstance(entry, dict):
                continue
            video_id = entry.get("id") if isinstance(entry.get("id"), str) else ""
            if not VIDEO_ID.fullmatch(video_id):
                video_id = video_id_from_url(str(entry.get("url") or "")) or ""
            if VIDEO_ID.fullmatch(video_id):
                ids.append(video_id)
            if len(ids) >= limit:
                break
        if not ids:
            raise TranscriptError(url, "The playlist did not contain any video ids.")
        return ids

    def _resolve_languages(self, video_id: str, languages: list[str]) -> list[str]:
        if languages != ["any"]:
            return languages or ["en"]
        try:
            tracks = self.list_tracks(video_id)
        except TranscriptError:
            return ["en"]
        manuals = [track for track in tracks if not track.get("is_generated")]
        pool = manuals or tracks
        for track in pool:
            code = str(track.get("language_code") or "")
            if code == "en" or code.startswith("en-"):
                return [code]
        if pool and pool[0].get("language_code"):
            return [str(pool[0]["language_code"])]
        return ["en"]

    def _library(self):
        if self._api is None:
            from youtube_transcript_api import YouTubeTranscriptApi

            self._api = YouTubeTranscriptApi(http_client=_session())
        return self._api

    def _fetch_library(self, video_id: str, languages: list[str]) -> TranscriptDoc:
        try:
            fetched = self._library().fetch(video_id, languages=languages)
        except TranscriptError:
            raise
        except Exception as exc:
            raise self._from_library_error(video_id, exc) from exc
        raw = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
        segments = []
        for item in raw:
            if isinstance(item, dict):
                segments.append(item)
            else:
                segments.append(
                    {
                        "text": getattr(item, "text", ""),
                        "start": getattr(item, "start", 0),
                        "duration": getattr(item, "duration", 0),
                    }
                )
        return build_document(
            video_id=video_id,
            title=oembed_title(video_id),
            language=getattr(fetched, "language", None),
            language_code=getattr(fetched, "language_code", None),
            is_generated=bool(getattr(fetched, "is_generated", False)),
            source="youtube-transcript-api",
            raw_segments=segments,
        )

    def _fetch_hosted(self, video_id: str, languages: list[str]) -> TranscriptDoc:
        params = urlencode(
            {
                "video_id": video_id,
                "video_url": f"https://www.youtube.com/watch?v={video_id}",
                "lang": languages[0],
                "languages": ",".join(languages),
            }
        )
        joiner = "&" if "?" in self.endpoint else "?"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint + joiner + params, headers=headers)
        try:
            with urlopen(request, timeout=45) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            raise TranscriptError(video_id, f"Transcript endpoint returned HTTP {exc.code}.") from exc
        except (OSError, URLError, ValueError) as exc:
            raise TranscriptError(video_id, "Transcript endpoint request failed.") from exc
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise TranscriptError(video_id, "Transcript endpoint did not return JSON.") from exc
        if not isinstance(payload, dict) or payload.get("error"):
            raise TranscriptError(video_id, "Transcript endpoint returned an error.")
        segments = segments_from_payload(payload)
        language_code = payload.get("language_code")
        if not isinstance(language_code, str):
            language = payload.get("language")
            language_code = language if isinstance(language, str) and len(language) <= 12 else languages[0]
        language = payload.get("language") if isinstance(payload.get("language"), str) else None
        generated = payload.get("is_generated") if isinstance(payload.get("is_generated"), bool) else None
        title = payload.get("title") if isinstance(payload.get("title"), str) else None
        return build_document(
            video_id=video_id,
            title=title,
            language=language,
            language_code=language_code,
            is_generated=generated,
            source="endpoint",
            raw_segments=segments,
        )

    def _fetch_ytdlp(self, video_id: str, languages: list[str]) -> TranscriptDoc:
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:
            raise TranscriptError(video_id, "yt-dlp is not installed.") from exc
        url = f"https://www.youtube.com/watch?v={video_id}"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            logger = _Log()
            options = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": languages,
                "subtitlesformat": "json3/vtt",
                "outtmpl": str(directory / "%(id)s"),
                "noplaylist": True,
                "logger": logger,
            }
            info = None
            try:
                with YoutubeDL(options) as downloader:
                    info = downloader.extract_info(url, download=True)
            except Exception as exc:
                raise self._from_ytdlp_error(video_id, exc) from exc
            files = [
                path
                for path in directory.iterdir()
                if path.suffix in {".json3", ".vtt"} and path.is_file()
            ]
            chosen = _pick_caption_file(files, languages)
            if chosen is None:
                detail = " ".join(logger.messages).lower()
                if any(marker in detail for marker in ("not a bot", "sign in to confirm", "too many requests", "error 429")):
                    raise TranscriptError(video_id, BLOCKED_MESSAGE, blocked=True)
                raise TranscriptError(video_id, "No caption track in the requested languages.")
            language_code = _language_from_filename(chosen, languages) or languages[0]
            title = info.get("title") if isinstance(info, dict) else None
            if not isinstance(title, str) or not title.strip():
                title = oembed_title(video_id)
            return build_document(
                video_id=video_id,
                title=title.strip() if isinstance(title, str) else None,
                language=language_code,
                language_code=language_code,
                is_generated=_generated_flag(info if isinstance(info, dict) else None, language_code),
                source="yt-dlp",
                raw_segments=segments_from_caption_file(chosen),
            )

    def _fetch_invidious(self, video_id: str, languages: list[str]) -> TranscriptDoc:
        last = "Public caption mirrors did not return a transcript."
        for host in _INVIDIOUS_HOSTS:
            try:
                return self._fetch_invidious_host(host, video_id, languages)
            except TranscriptError as exc:
                if exc.terminal:
                    raise
                last = str(exc)
        raise TranscriptError(video_id, last)

    def _fetch_invidious_host(self, host: str, video_id: str, languages: list[str]) -> TranscriptDoc:
        listing = _get_json(f"{host}/api/v1/captions/{video_id}")
        tracks = listing.get("captions") if isinstance(listing, dict) else None
        track = _pick_invidious_track(tracks or [], languages)
        if track is None:
            raise TranscriptError(video_id, "No caption track in the requested languages.")
        caption_url = track["url"]
        if caption_url.startswith("/"):
            caption_url = host + caption_url
        elif not caption_url.startswith("http"):
            caption_url = f"{host}/api/v1/captions/{video_id}?" + urlencode({"label": track["label"]})
        body = _get_text(caption_url)
        if "-->" not in body:
            raise TranscriptError(video_id, "The caption mirror returned an empty track.")
        raw = segments_from_vtt(body)
        normalized = normalize_segments(raw)
        generated = True if looks_rolling(normalized) else False
        return build_document(
            video_id=video_id,
            title=oembed_title(video_id),
            language=track["label"] or track["language_code"],
            language_code=track["language_code"],
            is_generated=generated,
            source="invidious",
            raw_segments=raw,
        )

    def _from_library_error(self, video_id: str, exc: BaseException) -> TranscriptError:
        name = type(exc).__name__
        if name in _LIBRARY_BLOCKED:
            return TranscriptError(video_id, BLOCKED_MESSAGE, blocked=True)
        if name in _LIBRARY_TERMINAL:
            return TranscriptError(video_id, _LIBRARY_TERMINAL[name], terminal=True)
        if name == "NoTranscriptFound":
            return TranscriptError(video_id, "No caption track in the requested languages.")
        return TranscriptError(video_id, _short_failure(name, exc))

    def _from_ytdlp_error(self, video_id: str, exc: BaseException) -> TranscriptError:
        text = str(exc).lower()
        blocked_markers = (
            "not a bot",
            "sign in to confirm",
            "too many requests",
            "error 429",
            "ip has been blocked",
            "ipblocked",
            "requestblocked",
        )
        if any(marker in text for marker in blocked_markers):
            return TranscriptError(video_id, BLOCKED_MESSAGE, blocked=True)
        if "age" in text and "confirm your age" in text:
            return TranscriptError(
                video_id,
                "This video is age-restricted. Public caption fetch cannot read it.",
                terminal=True,
            )
        return TranscriptError(video_id, _short_failure(type(exc).__name__, exc))


def _pick_caption_file(files: list[Path], languages: list[str]) -> Path | None:
    if not files:
        return None

    def rank(path: Path) -> tuple:
        matched = len(languages)
        name = path.name
        for index, code in enumerate(languages):
            if re.search(rf"\.{re.escape(code)}(?:[.-])", name, re.IGNORECASE):
                matched = index
                break
        extension = 0 if path.suffix == ".json3" else 1
        return (matched, extension, name)

    return sorted(files, key=rank)[0]
