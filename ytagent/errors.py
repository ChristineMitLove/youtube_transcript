BLOCKED_MESSAGE = (
    "YouTube blocked the caption request from this network. "
    "This agent only reads public caption tracks and does not try to get around that block. "
    "Run it from a connection YouTube accepts, fetch fewer videos, "
    "or set YOUTUBE_TRANSCRIPT_ENDPOINT to an https transcript API you control."
)


class TranscriptError(Exception):
    """A caption fetch failed for one video or playlist."""

    def __init__(
        self,
        video_id: str,
        message: str,
        *,
        blocked: bool = False,
        terminal: bool = False,
    ):
        super().__init__(message)
        self.video_id = video_id
        self.blocked = blocked
        self.terminal = terminal
