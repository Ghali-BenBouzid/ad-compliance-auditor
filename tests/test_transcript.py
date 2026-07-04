import sys
from unittest.mock import patch, MagicMock
from backend.src.transcript.youtube import YouTubeTranscriptProvider


def test_extract_id():
    p = YouTubeTranscriptProvider()
    assert p._extract_id("https://www.youtube.com/watch?v=keOaQm6RpBg") == "keOaQm6RpBg"
    assert p._extract_id("https://youtu.be/keOaQm6RpBg") == "keOaQm6RpBg"


def test_youtube_get_insights():
    snippet = MagicMock()
    snippet.text = "hello world"
    fake_api_instance = MagicMock()
    fake_api_instance.fetch.return_value = [snippet]
    fake_api_cls = MagicMock(return_value=fake_api_instance)
    with patch("backend.src.transcript.youtube.YouTubeTranscriptApi", fake_api_cls):
        out = YouTubeTranscriptProvider().get_insights("https://youtu.be/keOaQm6RpBg")
    assert out["transcript"] == "hello world"
    assert out["ocr_text"] == []
    assert out["video_metadata"]["platform"] == "youtube"


def test_factory_dispatch():
    from backend.src.config import Settings
    from backend.src.transcript import get_transcript_provider
    s = Settings.from_env().__class__(
        llm_model="x", embeddings_model="x", vector_store="chroma",
        transcript_provider="youtube", chroma_dir=".chroma", chroma_collection="c",
        azure_search_endpoint=None, azure_search_key=None, azure_search_index=None)
    assert isinstance(get_transcript_provider(s), YouTubeTranscriptProvider)


if __name__ == "__main__":
    test_extract_id()
    test_youtube_get_insights()
    test_factory_dispatch()
    print("ok")
