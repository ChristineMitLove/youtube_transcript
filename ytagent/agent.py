"""Run a caption fetch on a list of videos, or hand the task to Grok."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ytagent.client import CaptionClient
from ytagent.errors import TranscriptError
from ytagent.ids import VIDEO_ID, classify, targets_in_text, video_id_from_url
from ytagent.store import TranscriptDoc, load_transcript, paths_for, save_transcript

TEXT_LIMIT = 60_000
MODEL = "grok-4.7"

SYSTEM_PROMPT = (
    "You fetch public YouTube caption tracks for videos the user names. "
    "Use the tools. Do not invent transcript text. Do not download video or audio. "
    "If a tool says YouTube blocked the request, stop and tell the user. Do not retry it. "
    "Report the title, video id, language, whether the captions were automatic, and the saved file path. "
    "Summarize only when the user asked for a summary, and base that summary only on tool results."
)

TOOLS = [
    {
        "type": "function",
        "name": "resolve_targets",
        "description": "Turn YouTube video URLs, playlist URLs, or an 11-character video id into video ids. Use this first.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "A video URL, a playlist URL, a bare video id, or several of those separated by newlines.",
                }
            },
            "required": ["text"],
        },
    },
    {
        "type": "function",
        "name": "list_caption_tracks",
        "description": "List public caption languages for one video.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_id": {
                    "type": "string",
                    "description": "An 11-character video id or a YouTube video URL.",
                }
            },
            "required": ["video_id"],
        },
    },
    {
        "type": "function",
        "name": "fetch_transcript",
        "description": "Fetch the public caption track for one video and save it. Returns the transcript text.",
        "parameters": {
            "type": "object",
            "properties": {
                "video_id": {
                    "type": "string",
                    "description": "An 11-character video id or a YouTube video URL.",
                },
                "languages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Caption language codes in priority order, for example ['en']. Omit to use the agent's default. Use ['any'] to take the best available track.",
                },
            },
            "required": ["video_id"],
        },
    },
]


class TranscriptAgent:
    def __init__(
        self,
        *,
        out_dir: Path | str = "transcripts",
        languages: list[str] | None = None,
        limit: int = 20,
        pause_s: float = 1.5,
        force: bool = False,
        client: CaptionClient | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.languages = languages or ["en"]
        self.limit = limit
        self.pause_s = pause_s
        self.force = force
        self.client = client or CaptionClient()
        self.api_key = api_key if api_key is not None else os.environ.get("XAI_API_KEY")
        self.model = model or os.environ.get("YTAGENT_MODEL") or MODEL
        self.cache: dict[str, TranscriptDoc] = {}
        self.network_fetches = 0
        self.halted = False
        self.trace: list[dict] = []

    def run_direct(self, items: list[str]) -> list[dict]:
        results: list[dict] = []
        video_ids, problems = self._collect_ids(items)
        results.extend(problems)
        for video_id in video_ids:
            if self.halted:
                results.append(
                    {
                        "ok": False,
                        "video_id": video_id,
                        "blocked": True,
                        "error": "Skipped because YouTube blocked an earlier caption request.",
                    }
                )
                continue
            outcome = self._fetch_one(video_id, self.languages)
            results.append(outcome)
            self.trace.append(outcome)
            if outcome.get("blocked"):
                self.halted = True
        return results

    def run_task(self, task: str) -> str:
        if not self.api_key:
            raise TranscriptError("", "XAI_API_KEY is not set.")
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url="https://api.x.ai/v1")
        response = client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nTask:\n{task}"}],
            tools=TOOLS,
        )
        for _ in range(8):
            calls = [item for item in _output(response) if item.get("type") == "function_call"]
            if not calls:
                break
            outputs = []
            for call in calls:
                result = self._dispatch(call.get("name") or "", call.get("arguments"))
                outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.get("call_id"),
                        "output": json.dumps(result, ensure_ascii=False),
                    }
                )
            response = client.responses.create(
                model=self.model,
                input=outputs,
                tools=TOOLS,
                previous_response_id=response.id,
            )
        text = _message_text(response)
        return text or "The agent finished without a written report. Check the saved transcript files."

    def _collect_ids(self, items: list[str]) -> tuple[list[str], list[dict]]:
        video_ids: list[str] = []
        problems: list[dict] = []
        seen: set[str] = set()
        for item in items:
            item = item.strip()
            if not item or item.startswith("#"):
                continue
            if len(video_ids) >= self.limit:
                break
            kind, value = classify(item)
            if kind == "unknown":
                problems.append(
                    {
                        "ok": False,
                        "target": item,
                        "error": "Not a YouTube video or playlist URL.",
                    }
                )
                continue
            if kind == "playlist":
                if self.halted:
                    problems.append(
                        {
                            "ok": False,
                            "target": item,
                            "blocked": True,
                            "error": "Skipped because YouTube blocked an earlier caption request.",
                        }
                    )
                    continue
                try:
                    expanded = self.client.expand_playlist(item, self.limit - len(video_ids))
                except TranscriptError as exc:
                    problems.append(
                        {
                            "ok": False,
                            "target": item,
                            "blocked": exc.blocked,
                            "error": str(exc),
                        }
                    )
                    if exc.blocked:
                        self.halted = True
                    continue
                found = expanded
            else:
                found = [value]
            for video_id in found:
                if video_id in seen:
                    continue
                seen.add(video_id)
                video_ids.append(video_id)
                if len(video_ids) >= self.limit:
                    break
        return video_ids, problems

    def _fetch_one(self, video_id: str, languages: list[str] | None) -> dict:
        try:
            video_id = self._normalize_video_id(video_id)
        except TranscriptError as exc:
            return {"ok": False, "target": video_id, "error": str(exc)}
        chosen = languages or self.languages
        if video_id in self.cache:
            return {
                "ok": True,
                "cached": True,
                "video_id": video_id,
                "doc": self.cache[video_id],
                "paths": paths_for(self.out_dir, video_id),
            }
        if not self.force:
            existing = load_transcript(self.out_dir, video_id)
            if existing is not None:
                self.cache[video_id] = existing
                return {
                    "ok": True,
                    "skipped": True,
                    "video_id": video_id,
                    "doc": existing,
                    "paths": paths_for(self.out_dir, video_id),
                }
        if self.halted:
            return {
                "ok": False,
                "video_id": video_id,
                "blocked": True,
                "error": "Stopped because YouTube blocked a caption request.",
            }
        if self.network_fetches >= self.limit:
            return {
                "ok": False,
                "video_id": video_id,
                "error": f"Stopped at the limit of {self.limit} videos.",
            }
        if self.network_fetches and self.pause_s:
            time.sleep(self.pause_s)
        self.network_fetches += 1
        try:
            document = self.client.fetch(video_id, chosen)
        except TranscriptError as exc:
            return {
                "ok": False,
                "video_id": video_id,
                "blocked": exc.blocked,
                "error": str(exc),
            }
        paths = save_transcript(document, self.out_dir)
        self.cache[video_id] = document
        return {"ok": True, "video_id": video_id, "doc": document, "paths": paths}

    def _normalize_video_id(self, value: str) -> str:
        text = value.strip()
        if VIDEO_ID.fullmatch(text):
            return text
        video_id = video_id_from_url(text)
        if video_id:
            return video_id
        raise TranscriptError(text, "Pass an 11-character video id or a YouTube video URL.")

    def _dispatch(self, name: str, raw_arguments) -> dict:
        try:
            arguments = _load_arguments(raw_arguments)
        except (json.JSONDecodeError, TranscriptError) as exc:
            return {"ok": False, "error": f"Bad tool arguments: {exc}"}
        try:
            if name == "resolve_targets":
                return self._tool_resolve(str(arguments.get("text") or ""))
            if name == "list_caption_tracks":
                return self._tool_list(str(arguments.get("video_id") or ""))
            if name == "fetch_transcript":
                languages = arguments.get("languages")
                if languages is not None and not isinstance(languages, list):
                    return {"ok": False, "error": "languages must be a list of language codes."}
                return self._tool_fetch(
                    str(arguments.get("video_id") or ""),
                    [str(code) for code in languages] if languages else None,
                )
            return {"ok": False, "error": f"Unknown tool: {name}"}
        except TranscriptError as exc:
            return {"ok": False, "error": str(exc), "blocked": exc.blocked}

    def _tool_resolve(self, text: str) -> dict:
        items = targets_in_text(text)
        if not items:
            return {"ok": False, "video_ids": [], "error": "No YouTube URL or video id found."}
        video_ids, problems = self._collect_ids(items)
        return {
            "ok": not problems or bool(video_ids),
            "video_ids": video_ids,
            "problems": problems,
            "limit": self.limit,
        }

    def _tool_list(self, value: str) -> dict:
        video_id = self._normalize_video_id(value)
        tracks = self.client.list_tracks(video_id)
        return {"ok": True, "video_id": video_id, "tracks": tracks}

    def _tool_fetch(self, value: str, languages: list[str] | None) -> dict:
        outcome = self._fetch_one(value, languages)
        self.trace.append(outcome)
        if outcome.get("blocked"):
            self.halted = True
        return public_result(outcome, include_text=True)


def public_result(outcome: dict, *, include_text: bool) -> dict:
    if not outcome.get("ok"):
        return {
            "ok": False,
            "video_id": outcome.get("video_id") or outcome.get("target"),
            "error": outcome.get("error"),
            "blocked": bool(outcome.get("blocked")),
        }
    document: TranscriptDoc = outcome["doc"]
    payload = {
        "ok": True,
        "video_id": document.video_id,
        "title": document.title,
        "language": document.language,
        "language_code": document.language_code,
        "is_generated": document.is_generated,
        "source": document.source,
        "segment_count": len(document.segments),
        "saved": outcome.get("paths"),
        "skipped": bool(outcome.get("skipped")),
        "cached": bool(outcome.get("cached")),
        "preview": _preview(document.text),
    }
    if include_text:
        payload["text"] = document.text[:TEXT_LIMIT]
        payload["truncated"] = len(document.text) > TEXT_LIMIT
    return payload


def _preview(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def _load_arguments(raw) -> dict:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TranscriptError("", "Tool arguments were not an object.")
    return data


def _output(response) -> list[dict]:
    items = []
    for item in getattr(response, "output", []) or []:
        if isinstance(item, dict):
            items.append(item)
            continue
        data = {
            "type": getattr(item, "type", None),
            "name": getattr(item, "name", None),
            "arguments": getattr(item, "arguments", None),
            "call_id": getattr(item, "call_id", None),
            "content": getattr(item, "content", None),
        }
        items.append(data)
    return items


def _message_text(response) -> str:
    parts: list[str] = []
    for item in _output(response):
        if item.get("type") != "message":
            continue
        content = item.get("content") or []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if text:
                parts.append(text)
    return "\n".join(parts).strip()
