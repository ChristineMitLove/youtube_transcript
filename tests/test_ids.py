import tempfile
import unittest
from pathlib import Path

from ytagent.ids import classify, targets_from_file, targets_in_text, video_id_from_url

VIDEO = "dQw4w9WgXcQ"
PLAYLIST = "https://www.youtube.com/playlist?list=PLabcdefghijklmnopqr"


class ParseTests(unittest.TestCase):
    def test_watch_short_embed_and_live_urls(self):
        samples = [
            f"https://www.youtube.com/watch?v={VIDEO}",
            f"https://www.youtube.com/watch?v={VIDEO}&list=PLabcdefghijklmnopqr",
            f"https://youtu.be/{VIDEO}",
            f"https://youtu.be/{VIDEO}/",
            f"https://www.youtube.com/shorts/{VIDEO}",
            f"https://www.youtube.com/embed/{VIDEO}",
            f"https://www.youtube.com/live/{VIDEO}",
            f"https://m.youtube.com/watch?v={VIDEO}",
            f"https://music.youtube.com/watch?v={VIDEO}",
            f"https://www.youtube-nocookie.com/embed/{VIDEO}",
            f"youtube.com/watch?v={VIDEO}",
            VIDEO,
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(video_id_from_url(sample), VIDEO)
                self.assertEqual(classify(sample), ("video", VIDEO))

    def test_playlist_without_a_video_id(self):
        self.assertEqual(classify(PLAYLIST), ("playlist", PLAYLIST))

    def test_rejects_other_sites_and_bad_ids(self):
        self.assertEqual(classify(f"https://example.com/watch?v={VIDEO}")[0], "unknown")
        self.assertIsNone(video_id_from_url("dQw4w9WgXc"))
        self.assertEqual(targets_in_text("fetch the transcripts please"), [])

    def test_sentence_keeps_words_and_urls(self):
        text = f"Please fetch the transcripts from https://youtu.be/{VIDEO} today."
        self.assertEqual(targets_in_text(text), [f"https://youtu.be/{VIDEO}"])

    def test_file_skips_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "urls.txt"
            path.write_text(f"# comment\n\n{VIDEO}\n{PLAYLIST}\n", encoding="utf-8")
            self.assertEqual(targets_from_file(str(path)), [VIDEO, PLAYLIST])


if __name__ == "__main__":
    unittest.main()
