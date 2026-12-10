"""Hit YouTube only when YTAGENT_LIVE=1. Most cloud networks are refused."""

import os
import unittest

from ytagent.client import CaptionClient


@unittest.skipUnless(os.environ.get("YTAGENT_LIVE") == "1", "set YTAGENT_LIVE=1 to request a public caption track")
class LiveCaptionTests(unittest.TestCase):
    def test_short_public_video(self):
        # "Me at the zoo", the first YouTube video. It has a short public caption track.
        document = CaptionClient(endpoint="").fetch("jNQXAC9IVRw", ["en"])
        self.assertTrue(document.text.strip())
        self.assertEqual(document.video_id, "jNQXAC9IVRw")


if __name__ == "__main__":
    unittest.main()
