import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_model: str
    embeddings_model: str
    vector_store: str
    transcript_provider: str
    chroma_dir: str
    chroma_collection: str
    azure_search_endpoint: str | None
    azure_search_key: str | None
    azure_search_index: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_model=os.getenv("LLM_MODEL", "openai:gpt-4o-mini"),
            embeddings_model=os.getenv("EMBEDDINGS_MODEL", "openai:text-embedding-3-small"),
            vector_store=os.getenv("VECTOR_STORE", "chroma"),
            transcript_provider=os.getenv("TRANSCRIPT_PROVIDER", "local"),
            chroma_dir=os.getenv("CHROMA_DIR", ".chroma"),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "compliance_rules"),
            azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            azure_search_key=os.getenv("AZURE_SEARCH_API_KEY"),
            azure_search_index=os.getenv("AZURE_SEARCH_INDEX_NAME"),
        )
