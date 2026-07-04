import os
from unittest.mock import patch, MagicMock
from backend.src.config import Settings
import backend.src.providers as providers


def test_vector_store_chroma_selected():
    s = Settings.from_env().__class__(
        llm_model="openai:gpt-4o-mini", embeddings_model="openai:text-embedding-3-small",
        vector_store="chroma", transcript_provider="local", chroma_dir=".chroma",
        chroma_collection="c", azure_search_endpoint=None, azure_search_key=None,
        azure_search_index=None)
    fake_chroma = MagicMock(name="Chroma")
    with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=fake_chroma)}):
        providers.get_vector_store(embeddings=MagicMock(), settings=s)
    assert fake_chroma.called


def test_vector_store_unknown_raises():
    s = Settings.from_env().__class__(
        llm_model="x", embeddings_model="x", vector_store="bogus",
        transcript_provider="local", chroma_dir=".chroma", chroma_collection="c",
        azure_search_endpoint=None, azure_search_key=None, azure_search_index=None)
    try:
        providers.get_vector_store(embeddings=MagicMock(), settings=s)
        assert False, "expected ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    test_vector_store_chroma_selected()
    test_vector_store_unknown_raises()
    print("ok")
