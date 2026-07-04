from typing import Protocol, TypedDict


class Insights(TypedDict):
    transcript: str
    ocr_text: list[str]
    video_metadata: dict


class TranscriptProvider(Protocol):
    def get_insights(self, video_url: str) -> Insights:
        """Extract transcript, on-screen text (OCR), and metadata from a video URL."""
        ...
