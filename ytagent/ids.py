"""Parse YouTube video and playlist URLs. No network."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL = re.compile(r"https?://[^\s<>\"']+")
_HOSTS = {
    "youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "youtu.be",
}


def _parsed(value: str):
    text = value.strip()
    if "://" not in text:
        text = "https://" + text
    try:
        parsed = urlparse(text)
    except ValueError:
        return None
    if not parsed.netloc:
        return None
    return parsed


def _host(parsed) -> str:
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def video_id_from_url(value: str) -> str | None:
    """Return the 11-character video id, or None when `value` is not a video."""
    text = value.strip()
    if VIDEO_ID.fullmatch(text):
        return text
    parsed = _parsed(text)
    if parsed is None or _host(parsed) not in _HOSTS:
        return None
    if _host(parsed) == "youtu.be":
        part = parsed.path.strip("/").split("/")[0]
        return part if VIDEO_ID.fullmatch(part) else None
    query = parse_qs(parsed.query)
    if "v" in query and query["v"] and VIDEO_ID.fullmatch(query["v"][0]):
        return query["v"][0]
    parts = [part for part in parsed.path.split("/") if part]
    for marker in ("shorts", "embed", "live", "v"):
        if marker in parts:
            index = parts.index(marker)
            if index + 1 < len(parts) and VIDEO_ID.fullmatch(parts[index + 1]):
                return parts[index + 1]
    return None


def playlist_id_from_url(value: str) -> str | None:
    parsed = _parsed(value.strip())
    if parsed is None or _host(parsed) not in _HOSTS:
        return None
    query = parse_qs(parsed.query)
    playlist_id = (query.get("list") or [None])[0]
    if playlist_id and re.fullmatch(r"[A-Za-z0-9_-]{10,80}", playlist_id):
        return playlist_id
    return None


def classify(value: str) -> tuple[str, str]:
    """Classify one user target.

    A watch URL that also carries a playlist id is one video. A playlist URL
    with no video id is a playlist. Anything else is unknown.
    """
    raw = value.strip()
    video_id = video_id_from_url(raw)
    playlist_id = playlist_id_from_url(raw)
    if video_id and playlist_id:
        return ("video", video_id)
    if playlist_id and not video_id:
        return ("playlist", raw)
    if video_id:
        return ("video", video_id)
    return ("unknown", raw)


def extract_urls(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL.findall(text):
        url = match.rstrip(".,);]>\"'")
        if url not in seen:
            seen.add(url)
            found.append(url)
    return found


def targets_in_text(text: str) -> list[str]:
    """Pull video URLs, playlist URLs, or one bare video id out of text.

    Ordinary words are never treated as video ids. An 11-letter word such as
    "transcripts" must not become a fetch.
    """
    stripped = text.strip()
    if not stripped:
        return []
    if VIDEO_ID.fullmatch(stripped):
        return [stripped]
    if "\n" not in stripped and (
        video_id_from_url(stripped) or playlist_id_from_url(stripped)
    ):
        return [stripped]
    if "\n" in stripped:
        rows: list[str] = []
        seen: set[str] = set()
        for line in stripped.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if video_id_from_url(line) or playlist_id_from_url(line):
                if line not in seen:
                    seen.add(line)
                    rows.append(line)
        if rows:
            return rows
    return extract_urls(stripped)


def targets_from_file(path: str) -> list[str]:
    from pathlib import Path

    rows: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(line)
    return rows
