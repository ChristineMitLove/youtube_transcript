import tempfile
import unittest
from pathlib import Path

from ytagent.clean import prepare_segments, segments_from_caption_file
from ytagent.store import build_document, load_transcript, save_transcript


class CleanTests(unittest.TestCase):
    def test_rolling_auto_captions_collapse_to_one_phrase(self):
        raw = [
            {"text": "hello", "start": 0, "duration": 1},
            {"text": "hello world", "start": 1, "duration": 1},
            {"text": "hello world this", "start": 2, "duration": 1},
            {"text": "world this is", "start": 3, "duration": 1},
        ]
        segments = prepare_segments(raw, is_generated=True)
        self.assertEqual([segment["text"] for segment in segments], ["hello world this is"])

    def test_manual_captions_keep_separate_lines(self):
        raw = [
            {"text": "Hello there.", "start": 0, "duration": 1},
            {"text": "How are you?", "start": 1.1, "duration": 1},
        ]
        segments = prepare_segments(raw, is_generated=False)
        self.assertEqual([segment["text"] for segment in segments], ["Hello there.", "How are you?"])

    def test_exact_duplicate_cues_drop(self):
        raw = [
            {"text": "hello", "start": 0, "duration": 1},
            {"text": "hello", "start": 1, "duration": 1},
            {"text": "world", "start": 2, "duration": 1},
        ]
        segments = prepare_segments(raw, is_generated=False)
        self.assertEqual([segment["text"] for segment in segments], ["hello", "world"])

    def test_vtt_timing_and_tags(self):
        raw = """WEBVTT

00:00:01.000 --> 00:00:02.500 align:start
<c>Hello</c> there

00:00:02.500 --> 00:00:03.500
Hello there
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.vtt"
            path.write_text(raw, encoding="utf-8")
            segments = segments_from_caption_file(path)
        self.assertEqual(segments[0]["text"], "Hello there")
        self.assertEqual(segments[0]["start"], 1.0)
        self.assertEqual(len(segments), 2)

    def test_json3_events(self):
        payload = """
        {"events": [
            {"tStartMs": 0, "dDurationMs": 500, "segs": [{"utf8": "hello "}, {"utf8": "world"}]},
            {"tStartMs": 500, "dDurationMs": 500, "segs": [{"utf8": "\\n"}]}
        ]}
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.json3"
            path.write_text(payload, encoding="utf-8")
            segments = segments_from_caption_file(path)
        self.assertEqual(segments, [{"text": "hello world", "start": 0.0, "duration": 0.5}])

    def test_save_and_load_roundtrip(self):
        document = build_document(
            video_id="abcdefghijk",
            title="Sample",
            language="English",
            language_code="en",
            is_generated=False,
            source="test",
            raw_segments=[{"text": "Hello there.", "start": 65, "duration": 2}],
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = save_transcript(document, directory)
            loaded = load_transcript(directory, "abcdefghijk")
            text = Path(paths["txt"]).read_text(encoding="utf-8")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.text, "Hello there.")
        self.assertIn("[1:05] Hello there.", text)


if __name__ == "__main__":
    unittest.main()
