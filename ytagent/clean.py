"""Turn raw caption cues into readable lines. No network."""

from __future__ import annotations

import json
import re
from pathlib import Path

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def normalize_segments(segments: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for segment in segments:
        text = _SPACE.sub(" ", _TAG.sub("", str(segment.get("text", "")))).strip()
        if not text:
            continue
        cleaned.append(
            {
                "text": text,
                "start": float(segment.get("start") or 0),
                "duration": float(segment.get("duration") or 0),
            }
        )
    return cleaned


def drop_exact_duplicates(segments: list[dict]) -> list[dict]:
    kept: list[dict] = []
    previous = None
    for segment in segments:
        if segment["text"] == previous:
            continue
        kept.append(segment)
        previous = segment["text"]
    return kept


def _words(text: str) -> list[str]:
    return text.split()


def word_overlap(previous: list[str], words: list[str]) -> int:
    """Length of the longest suffix of `previous` that is a prefix of `words`."""
    limit = min(len(previous), len(words))
    for size in range(limit, 0, -1):
        if previous[-size:] == words[:size]:
            return size
    return 0


def looks_rolling(segments: list[dict]) -> bool:
    """True when cues are sliding windows rather than incremental lines.

    Automatic captions often repeat the previous line and append a few words.
    A handful of shared words between real sentences should not trigger this.
    """
    hits = 0
    compared = 0
    previous_words: list[str] = []
    previous_text = ""
    for segment in segments:
        words = _words(segment["text"])
        if previous_words and words:
            compared += 1
            if segment["text"].startswith(previous_text) or previous_text.startswith(segment["text"]):
                hits += 1
            elif word_overlap(previous_words, words) >= 2:
                hits += 1
        previous_words = words
        previous_text = segment["text"]
    return compared >= 3 and hits / compared >= 0.5


def collapse_rolling(segments: list[dict]) -> list[dict]:
    collapsed: list[dict] = []
    previous: list[str] = []
    for segment in segments:
        words = _words(segment["text"])
        if not words:
            continue
        overlap = word_overlap(previous, words) if previous else 0
        fresh = words[overlap:]
        if fresh:
            collapsed.append(
                {
                    "text": " ".join(fresh),
                    "start": segment["start"],
                    "duration": segment["duration"],
                }
            )
        previous = words
    return collapsed


def merge_phrases(segments: list[dict], gap: float = 1.2, max_chars: int = 400) -> list[dict]:
    if not segments:
        return []
    merged = [dict(segments[0])]
    for segment in segments[1:]:
        current = merged[-1]
        pause = segment["start"] - (current["start"] + current["duration"])
        ended = current["text"].endswith((".", "?", "!", "。", "？", "！"))
        if pause <= gap and not ended and len(current["text"]) < max_chars:
            current["text"] = f"{current['text']} {segment['text']}"
            end = segment["start"] + segment["duration"]
            current["duration"] = max(current["duration"], end - current["start"])
        else:
            merged.append(dict(segment))
    return merged


def prepare_segments(segments: list[dict], is_generated: bool | None) -> list[dict]:
    """Clean cues.

    Manual captions stay as authored lines. Generated tracks, and tracks whose
    origin is unknown, lose rolling-window repeats and are joined into phrases.
    """
    cleaned = drop_exact_duplicates(normalize_segments(segments))
    if is_generated is False:
        return cleaned
    if looks_rolling(cleaned):
        cleaned = drop_exact_duplicates(collapse_rolling(cleaned))
    return merge_phrases(cleaned)


def segments_from_payload(payload: dict) -> list[dict]:
    """Read a hosted API body or a generic segment list."""
    raw = payload.get("segments")
    if raw is None:
        raw = payload.get("transcript")
    segments: list[dict] = []
    if isinstance(raw, str) and raw.strip():
        return [{"text": raw.strip(), "start": 0.0, "duration": 0.0}]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    segments.append({"text": text, "start": 0.0, "duration": 0.0})
                continue
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if text is None:
                text = item.get("utf8") or ""
            segments.append(
                {
                    "text": str(text),
                    "start": item.get("start") or item.get("offset") or 0,
                    "duration": item.get("duration") or item.get("dur") or 0,
                }
            )
    if not segments and isinstance(payload.get("text"), str) and payload["text"].strip():
        segments.append({"text": payload["text"].strip(), "start": 0.0, "duration": 0.0})
    return segments


def segments_from_json3(payload: dict) -> list[dict]:
    segments: list[dict] = []
    for event in payload.get("events") or []:
        if not isinstance(event, dict):
            continue
        pieces = []
        for piece in event.get("segs") or []:
            if isinstance(piece, dict):
                pieces.append(str(piece.get("utf8", "")))
        text = "".join(pieces)
        if not text.strip():
            continue
        segments.append(
            {
                "text": text,
                "start": float(event.get("tStartMs") or 0) / 1000,
                "duration": float(event.get("dDurationMs") or 0) / 1000,
            }
        )
    return segments


def _clock_to_seconds(value: str) -> float:
    stamp = value.strip().replace(",", ".")
    parts = stamp.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours = "0"
        minutes, seconds = parts
    else:
        return float(stamp)
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def segments_from_vtt(raw: str) -> list[dict]:
    segments: list[dict] = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        timing = None
        lines: list[str] = []
        for line in block.splitlines():
            line = line.strip()
            if not line or line == "WEBVTT" or line.startswith(("Kind:", "Language:", "NOTE", "STYLE", "REGION")):
                continue
            if "-->" in line:
                timing = line
                continue
            if re.fullmatch(r"\d+", line):
                continue
            lines.append(_TAG.sub("", line))
        if timing is None or not lines:
            continue
        left, right = timing.split("-->", 1)
        try:
            start = _clock_to_seconds(left.split()[0])
            end = _clock_to_seconds(right.split()[0])
        except (ValueError, IndexError):
            continue
        text = " ".join(part.strip() for part in lines if part.strip())
        if text:
            segments.append({"text": text, "start": start, "duration": max(0.0, end - start)})
    return segments


def segments_from_caption_file(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".vtt":
        return segments_from_vtt(raw)
    data = json.loads(raw)
    if isinstance(data, dict) and "events" in data:
        return segments_from_json3(data)
    if isinstance(data, dict):
        return segments_from_payload(data)
    if isinstance(data, list):
        return segments_from_payload({"segments": data})
    return []
