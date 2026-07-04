from backend.src.config import Settings
from backend.src.transcript.base import Insights, TranscriptProvider


def get_transcript_provider(settings: Settings | None = None) -> TranscriptProvider:
    settings = settings or Settings.from_env()
    name = settings.transcript_provider

    if name == "local":
        from backend.src.transcript.local import LocalTranscriptProvider
        return LocalTranscriptProvider()
    if name == "youtube":
        from backend.src.transcript.youtube import YouTubeTranscriptProvider
        return YouTubeTranscriptProvider()
    if name == "azure":
        from backend.src.transcript.azure import AzureTranscriptProvider
        return AzureTranscriptProvider()
    raise ValueError(f"Unknown TRANSCRIPT_PROVIDER: {name}")


__all__ = ["get_transcript_provider", "TranscriptProvider", "Insights"]
