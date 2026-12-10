"""Command line for the YouTube transcript agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ytagent.agent import TranscriptAgent, public_result
from ytagent.client import CaptionClient
from ytagent.errors import TranscriptError
from ytagent.ids import classify, targets_from_file, targets_in_text


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def parse_languages(values: list[str] | None) -> list[str]:
    if not values:
        return ["en"]
    languages: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                languages.append(part)
    return languages or ["en"]


def wants_summary(task: str) -> bool:
    lowered = task.lower()
    return any(word in lowered for word in ("summar", "explain", "outline", "key point", "tl;dr", "tldr"))


def preview(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def format_human(results: list[dict], include_text: bool) -> str:
    lines: list[str] = []
    saved = skipped = failed = 0
    for row in results:
        if row.get("ok") and row.get("skipped"):
            skipped += 1
            lines.append(f"skip  {row['video_id']}  already saved  {row['paths']['txt']}")
        elif row.get("ok"):
            saved += 1
            document = row["doc"]
            if document.is_generated is True:
                kind = "auto"
            elif document.is_generated is False:
                kind = "manual"
            else:
                kind = "captions"
            via = "" if document.source == "youtube-transcript-api" else f"  via {document.source}"
            title = f"  {document.title}" if document.title else ""
            lines.append(
                f"ok    {document.video_id}  {document.language_code or '?'}  {kind}  {row['paths']['txt']}{via}{title}"
            )
            if include_text:
                lines.append(document.text)
            else:
                snippet = preview(document.text)
                if snippet:
                    lines.append(f"      {snippet}")
        else:
            failed += 1
            name = row.get("video_id") or row.get("target") or "?"
            lines.append(f"fail  {name}  {row.get('error')}")
    lines.append(f"{saved} saved, {skipped} skipped, {failed} failed")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch public YouTube captions for videos you name and save them as text and JSON."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Video URL, video id, playlist URL, or a quoted plain-language task",
    )
    parser.add_argument("--file", "-f", help="Text file with one URL or video id per line")
    parser.add_argument(
        "--lang",
        action="append",
        help="Caption language code, in priority order. Repeat the flag or use commas. 'any' picks the best track. Default: en",
    )
    parser.add_argument("--out", default="transcripts", help="Directory for .txt and .json files. Default: transcripts")
    parser.add_argument("--limit", type=int, default=20, help="Maximum videos to fetch, from 1 to 200. Default: 20")
    parser.add_argument("--pause", type=float, default=1.5, help="Seconds to wait between videos. Default: 1.5")
    parser.add_argument("--force", action="store_true", help="Fetch again even when a saved transcript exists")
    parser.add_argument("--print", dest="print_text", action="store_true", help="Print the full transcript")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print a JSON report")
    parser.add_argument("--task", help="Plain-language task. Uses Grok when XAI_API_KEY is set")
    parser.add_argument("--no-fallback", action="store_true", help="Do not try yt-dlp when the first fetch fails")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse video URLs and print ids. Playlist URLs are named, not expanded",
    )
    return parser


def _dry_run(items: list[str]) -> int:
    if not items:
        print("No targets.", file=sys.stderr)
        return 1
    for item in items:
        kind, value = classify(item)
        if kind == "video":
            print(f"video     {value}")
        elif kind == "playlist":
            print(f"playlist  {value}")
        else:
            print(f"unknown   {item}")
    return 0


def main(argv: list[str] | None = None, client: CaptionClient | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit < 1 or args.limit > 200:
        parser.error("--limit must be from 1 to 200")
    if args.pause < 0 or args.pause > 60:
        parser.error("--pause must be from 0 to 60 seconds")

    targets = list(args.targets)
    if args.file:
        try:
            targets.extend(targets_from_file(args.file))
        except OSError as exc:
            print(f"Could not read {args.file}: {exc}", file=sys.stderr)
            return 1

    task = args.task
    if not task and len(targets) == 1 and " " in targets[0] and classify(targets[0])[0] == "unknown":
        task = targets[0]
        targets = []
    if task and targets:
        task = task + "\n" + "\n".join(targets)
        targets = []

    if args.dry_run:
        return _dry_run(targets or targets_in_text(task or ""))

    if not task and not targets:
        parser.error("Pass a video URL, a playlist URL, a file of URLs, or a task.")

    languages = parse_languages(args.lang)
    try:
        caption_client = client or CaptionClient(allow_fallback=not args.no_fallback)
    except TranscriptError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    agent = TranscriptAgent(
        out_dir=args.out,
        languages=languages,
        limit=args.limit,
        pause_s=args.pause,
        force=args.force,
        client=caption_client,
    )

    if task and agent.api_key:
        try:
            answer = agent.run_task(task)
        except TranscriptError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Language model request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(answer)
        for row in agent.trace:
            if row.get("ok") and row.get("paths"):
                print(f"saved {row['paths']['txt']}", file=sys.stderr)
        if not answer:
            return 1
        if agent.trace and not any(row.get("ok") for row in agent.trace):
            return 1
        return 0

    if task:
        targets = targets_in_text(task)
        if not targets:
            print(
                "No video URL in that task. Pass a YouTube URL, or set XAI_API_KEY so Grok can plan the fetch.",
                file=sys.stderr,
            )
            return 1

    results = agent.run_direct(targets)
    if args.as_json:
        print(
            json.dumps(
                [public_result(row, include_text=args.print_text) for row in results],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(format_human(results, include_text=args.print_text))
    if task and wants_summary(task):
        print("Set XAI_API_KEY to summarize. The caption files above have the full text.", file=sys.stderr)
    return 0 if any(row.get("ok") for row in results) else 1
