"""Transcript documents and the files they are saved to."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ytagent.clean import prepare_segments
from ytagent.errors import TranscriptError


@dataclass
class TranscriptDoc:
    video_id: str
    title: str | None
    language: str | None
    language_code: str | None
    is_generated: bool | None
    source: str
    segments: list[dict]
    text: str


def build_document(
    *,
    video_id: str,
    title: str | None,
    language: str | None,
    language_code: str | None,
    is_generated: bool | None,
    source: str,
    raw_segments: list[dict],
) -> TranscriptDoc:
    segments = prepare_segments(raw_segments, is_generated)
    if not segments:
        raise TranscriptError(video_id, "The caption track was empty.")
    return TranscriptDoc(
        video_id=video_id,
        title=title,
        language=language,
        language_code=language_code,
        is_generated=is_generated,
        source=source,
        segments=segments,
        text="\n".join(segment["text"] for segment in segments),
    )


def paths_for(out_dir: Path | str, video_id: str) -> dict[str, str]:
    directory = Path(out_dir)
    return {
        "json": str(directory / f"{video_id}.json"),
        "txt": str(directory / f"{video_id}.txt"),
    }


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def format_timestamp(seconds: float) -> str:
    whole = max(0, int(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def timestamped_text(doc: TranscriptDoc) -> str:
    header = [f"# {doc.video_id}"]
    if doc.title:
        header.append(f"# {doc.title}")
    if doc.language_code:
        kind = "auto" if doc.is_generated else "manual" if doc.is_generated is False else "captions"
        header.append(f"# {doc.language_code} {kind}")
    lines = header + [""]
    for segment in doc.segments:
        lines.append(f"[{format_timestamp(segment['start'])}] {segment['text']}")
    return "\n".join(lines) + "\n"


def save_transcript(doc: TranscriptDoc, out_dir: Path | str) -> dict[str, str]:
    paths = paths_for(out_dir, doc.video_id)
    payload = asdict(doc)
    _atomic_write(Path(paths["json"]), json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(Path(paths["txt"]), timestamped_text(doc))
    return paths


def load_transcript(out_dir: Path | str, video_id: str) -> TranscriptDoc | None:
    path = Path(out_dir) / f"{video_id}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("video_id") != video_id:
        return None
    segments = data.get("segments")
    text = data.get("text")
    if not isinstance(segments, list) or not isinstance(text, str) or not text.strip():
        return None
    return TranscriptDoc(
        video_id=video_id,
        title=data.get("title") if isinstance(data.get("title"), str) else None,
        language=data.get("language") if isinstance(data.get("language"), str) else None,
        language_code=data.get("language_code") if isinstance(data.get("language_code"), str) else None,
        is_generated=data.get("is_generated") if isinstance(data.get("is_generated"), bool) else None,
        source=data.get("source") if isinstance(data.get("source"), str) else "file",
        segments=segments,
        text=text,
    )
