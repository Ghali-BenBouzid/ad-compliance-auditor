import os
import sys
from backend.src.config import Settings


def test_defaults(monkeypatch=None):
    for var in ["LLM_MODEL", "EMBEDDINGS_MODEL", "VECTOR_STORE", "TRANSCRIPT_PROVIDER"]:
        os.environ.pop(var, None)
    s = Settings.from_env()
    assert s.llm_model == "openai:gpt-4o-mini", s.llm_model
    assert s.embeddings_model == "openai:text-embedding-3-small", s.embeddings_model
    assert s.vector_store == "chroma", s.vector_store
    assert s.transcript_provider == "local", s.transcript_provider


def test_env_override():
    os.environ["VECTOR_STORE"] = "azure"
    os.environ["TRANSCRIPT_PROVIDER"] = "youtube"
    s = Settings.from_env()
    assert s.vector_store == "azure"
    assert s.transcript_provider == "youtube"
    os.environ.pop("VECTOR_STORE")
    os.environ.pop("TRANSCRIPT_PROVIDER")


if __name__ == "__main__":
    test_defaults()
    test_env_override()
    print("ok")
