import re
from youtube_transcript_api import YouTubeTranscriptApi

from backend.src.transcript.base import Insights

_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([\w-]{11})")


class YouTubeTranscriptProvider:
    """Light provider: pulls the published transcript. No download, no OCR."""

    def get_insights(self, video_url: str) -> Insights:
        video_id = self._extract_id(video_url)
        segments = YouTubeTranscriptApi().fetch(video_id)
        transcript = " ".join(s.text for s in segments).strip()
        return {
            "transcript": transcript,
            "ocr_text": [],
            "video_metadata": {"platform": "youtube", "source_video_id": video_id},
        }

    @staticmethod
    def _extract_id(url: str) -> str:
        m = _ID_RE.search(url)
        if not m:
            raise ValueError(f"Could not extract a YouTube video id from: {url}")
        return m.group(1)
