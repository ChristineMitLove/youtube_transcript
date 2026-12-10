import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ytagent.agent import TranscriptAgent
from ytagent.cli import main
from ytagent.errors import BLOCKED_MESSAGE, TranscriptError
from ytagent.store import build_document

VIDEO_A = "abcdefghijk"
VIDEO_B = "bcdefghijkl"
VIDEO_C = "cdefghijklm"
PLAYLIST = "https://www.youtube.com/playlist?list=PLabcdefghijklmnopqr"


def sample(video_id: str):
    return build_document(
        video_id=video_id,
        title="Sample",
        language="English",
        language_code="en",
        is_generated=False,
        source="fake",
        raw_segments=[{"text": "Hello there.", "start": 0, "duration": 1.5}],
    )


class FakeClient:
    def __init__(self):
        self.fetched: list[str] = []
        self.block_on: str | None = None

    def list_tracks(self, video_id: str):
        return [
            {
                "language": "English",
                "language_code": "en",
                "is_generated": False,
                "is_translatable": True,
            }
        ]

    def fetch(self, video_id: str, languages: list[str]):
        self.fetched.append(video_id)
        if video_id == self.block_on:
            raise TranscriptError(video_id, BLOCKED_MESSAGE, blocked=True)
        return sample(video_id)

    def expand_playlist(self, url: str, limit: int):
        return [VIDEO_A, VIDEO_B, VIDEO_C][:limit]


class AgentTests(unittest.TestCase):
    def test_direct_run_saves_and_respects_limit(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            agent = TranscriptAgent(out_dir=directory, client=client, pause_s=0, limit=1)
            results = agent.run_direct([f"https://youtu.be/{VIDEO_A}", f"https://youtu.be/{VIDEO_B}"])
            saved = list(Path(directory).glob("*.txt"))
        self.assertEqual(client.fetched, [VIDEO_A])
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["ok"])
        self.assertEqual(len(saved), 1)

    def test_block_stops_the_rest_of_the_batch(self):
        client = FakeClient()
        client.block_on = VIDEO_B
        with tempfile.TemporaryDirectory() as directory:
            agent = TranscriptAgent(out_dir=directory, client=client, pause_s=0, limit=10)
            results = agent.run_direct(
                [f"https://youtu.be/{VIDEO_A}", f"https://youtu.be/{VIDEO_B}", f"https://youtu.be/{VIDEO_C}"]
            )
        self.assertEqual(client.fetched, [VIDEO_A, VIDEO_B])
        self.assertTrue(results[0]["ok"])
        self.assertTrue(results[1]["blocked"])
        self.assertIn("Skipped", results[2]["error"])
        self.assertNotIn("proxy", results[1]["error"].lower())

    def test_existing_file_is_skipped_until_forced(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            save_agent = TranscriptAgent(out_dir=directory, client=client, pause_s=0)
            save_agent.run_direct([VIDEO_A])
            second = TranscriptAgent(out_dir=directory, client=client, pause_s=0)
            skipped = second.run_direct([VIDEO_A])
            forced = TranscriptAgent(out_dir=directory, client=client, pause_s=0, force=True)
            forced.run_direct([VIDEO_A])
        self.assertTrue(skipped[0]["skipped"])
        self.assertEqual(client.fetched, [VIDEO_A, VIDEO_A])

    def test_resolve_ignores_ordinary_words_and_limits_playlists(self):
        client = FakeClient()
        agent = TranscriptAgent(out_dir="unused", client=client, pause_s=0, limit=2)
        found = agent._tool_resolve(f"Please get the transcripts from https://youtu.be/{VIDEO_A}")
        self.assertEqual(found["video_ids"], [VIDEO_A])
        playlist = agent._tool_resolve(PLAYLIST)
        self.assertEqual(playlist["video_ids"], [VIDEO_A, VIDEO_B])

    def test_planner_calls_the_fetch_tool(self):
        client = FakeClient()
        responses = _ScriptedResponses()

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.responses = responses

        with tempfile.TemporaryDirectory() as directory:
            agent = TranscriptAgent(
                out_dir=directory,
                client=client,
                pause_s=0,
                api_key="test-key",
            )
            with patch("openai.OpenAI", FakeOpenAI):
                answer = agent.run_task(f"Fetch https://youtu.be/{VIDEO_A}")
            self.assertTrue((Path(directory) / f"{VIDEO_A}.txt").is_file())
        self.assertIn("Saved", answer)
        self.assertEqual(client.fetched, [VIDEO_A])
        self.assertEqual(responses.seen_models, ["grok-4.7", "grok-4.7"])


class CliTests(unittest.TestCase):
    def test_dry_run_and_json_report(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main([f"https://youtu.be/{VIDEO_A}", "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn(VIDEO_A, stdout.getvalue())
            self.assertEqual(client.fetched, [])

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(
                    [VIDEO_A, "--json", "--pause", "0", "--out", directory],
                    client=client,
                )
            self.assertEqual(code, 0)
            report = json.loads(stdout.getvalue())
        self.assertEqual(report[0]["video_id"], VIDEO_A)
        self.assertIn("Hello there.", report[0]["preview"])
        self.assertNotIn("text", report[0])

    def test_task_without_a_key_still_fetches_the_url(self):
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            stdout = io.StringIO()
            stderr = io.StringIO()
            env = os.environ.pop("XAI_API_KEY", None)
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = main(
                        [f"Summarize https://youtu.be/{VIDEO_A}", "--pause", "0", "--out", directory],
                        client=client,
                    )
            finally:
                if env is not None:
                    os.environ["XAI_API_KEY"] = env
        self.assertEqual(code, 0)
        self.assertIn(VIDEO_A, stdout.getvalue())
        self.assertIn("XAI_API_KEY", stderr.getvalue())


class _ScriptedResponses:
    def __init__(self):
        self.calls = 0
        self.seen_models: list[str] = []

    def create(self, **kwargs):
        self.calls += 1
        self.seen_models.append(kwargs["model"])
        if self.calls == 1:
            return SimpleNamespace(
                id="resp_1",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="fetch_transcript",
                        arguments=json.dumps({"video_id": VIDEO_A}),
                        call_id="call_1",
                    )
                ],
            )
        return SimpleNamespace(
            id="resp_2",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(text="Saved the transcript.")],
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
