import os
from unittest.mock import patch, MagicMock
from backend.src.config import Settings
import backend.src.providers as providers


def _settings(**overrides):
    base = dict(llm_model="openai:gpt-4o-mini", embeddings_model="openai:text-embedding-3-small",
                vector_store="chroma", transcript_provider="local", chroma_dir=".chroma",
                chroma_collection="c", azure_search_endpoint=None, azure_search_key=None,
                azure_search_index=None)
    base.update(overrides)
    return Settings(**base)


def test_vector_store_chroma_selected():
    s = _settings()
    fake_chroma = MagicMock(name="Chroma")
    with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=fake_chroma)}):
        providers.get_vector_store(embeddings=MagicMock(), settings=s)
    assert fake_chroma.called


def test_vector_store_unknown_raises():
    s = _settings(llm_model="x", embeddings_model="x", vector_store="bogus")
    try:
        providers.get_vector_store(embeddings=MagicMock(), settings=s)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_llm_openrouter_routing():
    s = _settings(llm_model="openrouter:openai/gpt-4o-mini")
    fake_init_chat_model = MagicMock()
    with patch("langchain.chat_models.init_chat_model", fake_init_chat_model):
        providers.get_llm(settings=s)
    args, kwargs = fake_init_chat_model.call_args
    assert args[0] == "openai/gpt-4o-mini"
    assert kwargs["model_provider"] == "openai"
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"


def test_embeddings_huggingface_routing():
    s = _settings(embeddings_model="huggingface:sentence-transformers/all-MiniLM-L6-v2")
    fake_embeddings_cls = MagicMock(name="HuggingFaceEmbeddings")
    fake_module = MagicMock(HuggingFaceEmbeddings=fake_embeddings_cls)
    with patch.dict("sys.modules", {"langchain_huggingface": fake_module}):
        providers.get_embeddings(settings=s)
    fake_embeddings_cls.assert_called_once_with(model_name="sentence-transformers/all-MiniLM-L6-v2")


if __name__ == "__main__":
    test_vector_store_chroma_selected()
    test_vector_store_unknown_raises()
    test_llm_openrouter_routing()
    test_embeddings_huggingface_routing()
    print("ok")
