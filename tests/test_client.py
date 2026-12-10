import os
import tempfile
import unittest
from pathlib import Path

from ytagent.client import (
    CaptionClient,
    _generated_flag,
    _language_from_filename,
    _pick_caption_file,
    _pick_invidious_track,
)
from ytagent.store import build_document
from ytagent.errors import TranscriptError


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.endpoint = os.environ.pop("YOUTUBE_TRANSCRIPT_ENDPOINT", None)
        self.key = os.environ.pop("YOUTUBE_TRANSCRIPT_API_KEY", None)

    def tearDown(self):
        if self.endpoint is not None:
            os.environ["YOUTUBE_TRANSCRIPT_ENDPOINT"] = self.endpoint
        if self.key is not None:
            os.environ["YOUTUBE_TRANSCRIPT_API_KEY"] = self.key

    def test_endpoint_must_be_https(self):
        with self.assertRaises(TranscriptError):
            CaptionClient(endpoint="http://example.com/transcript")

    def test_library_block_does_not_pass_through_bypass_advice(self):
        class RequestBlocked(Exception):
            pass

        client = CaptionClient(endpoint="")
        error = client._from_library_error(
            "abcdefghijk",
            RequestBlocked("Use rotating residential proxies to get around this IP block."),
        )
        self.assertTrue(error.blocked)
        self.assertNotIn("proxy", str(error).lower())
        self.assertNotIn("residential", str(error).lower())

    def test_terminal_library_errors_stop_the_chain(self):
        class TranscriptsDisabled(Exception):
            pass

        client = CaptionClient(endpoint="")
        error = client._from_library_error("abcdefghijk", TranscriptsDisabled("disabled"))
        self.assertTrue(error.terminal)
        self.assertFalse(error.blocked)

    def test_bot_wall_is_a_block(self):
        client = CaptionClient(endpoint="")
        error = client._from_ytdlp_error(
            "abcdefghijk",
            RuntimeError("Sign in to confirm you’re not a bot. Use --cookies-from-browser."),
        )
        self.assertTrue(error.blocked)
        self.assertNotIn("cookie", str(error).lower())

    def test_caption_file_preference_and_generated_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            vtt = folder / "abcdefghijk.en.vtt"
            json3 = folder / "abcdefghijk.en.json3"
            other = folder / "abcdefghijk.es.vtt"
            for path in (vtt, json3, other):
                path.write_text("x", encoding="utf-8")
            chosen = _pick_caption_file([vtt, json3, other], ["en", "es"])
            self.assertEqual(chosen, json3)
            self.assertEqual(_language_from_filename(json3, ["en"]), "en")
        self.assertIs(False, _generated_flag({"subtitles": {"en": []}, "automatic_captions": {"en": []}}, "en"))
        self.assertIs(True, _generated_flag({"subtitles": {}, "automatic_captions": {"en": []}}, "en"))

    def test_invidious_track_picker_prefers_requested_language(self):
        tracks = [
            {"label": "German", "languageCode": "de", "url": "/de"},
            {"label": "English", "languageCode": "en", "url": "/en"},
        ]
        picked = _pick_invidious_track(tracks, ["en"])
        self.assertEqual(picked["language_code"], "en")
        self.assertIsNone(_pick_invidious_track(tracks, ["fr"]))

    def test_blocked_direct_fetch_falls_through_to_caption_mirror(self):
        class Stub(CaptionClient):
            def __init__(self):
                super().__init__(endpoint="")
                self.calls = []

            def _fetch_library(self, video_id, languages):
                self.calls.append("library")
                raise TranscriptError(video_id, "blocked", blocked=True)

            def _fetch_ytdlp(self, video_id, languages):
                self.calls.append("ytdlp")
                raise TranscriptError(video_id, "blocked", blocked=True)

            def _fetch_invidious(self, video_id, languages):
                self.calls.append("invidious")
                return build_document(
                    video_id=video_id,
                    title="Sample",
                    language="English",
                    language_code="en",
                    is_generated=False,
                    source="invidious",
                    raw_segments=[{"text": "Hello there.", "start": 0, "duration": 1}],
                )

        client = Stub()
        document = client.fetch("abcdefghijk", ["en"])
        self.assertEqual(client.calls, ["library", "ytdlp", "invidious"])
        self.assertEqual(document.source, "invidious")
        self.assertEqual(document.text, "Hello there.")


if __name__ == "__main__":
    unittest.main()
