import os

from backend.src.config import Settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_llm(settings: Settings | None = None, **kwargs):
    from langchain.chat_models import init_chat_model
    settings = settings or Settings.from_env()
    kwargs.setdefault("temperature", 0.0)
    model = settings.llm_model
    if model.startswith("openrouter:"):
        kwargs.setdefault("base_url", OPENROUTER_BASE_URL)
        kwargs.setdefault("api_key", os.getenv("OPENROUTER_API_KEY"))
        return init_chat_model(model.split(":", 1)[1], model_provider="openai", **kwargs)
    return init_chat_model(model, **kwargs)


def get_embeddings(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    model = settings.embeddings_model
    if model.startswith("huggingface:"):
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=model.split(":", 1)[1])
    from langchain.embeddings import init_embeddings
    return init_embeddings(model)


def get_vector_store(embeddings=None, settings: Settings | None = None):
    settings = settings or Settings.from_env()
    embeddings = embeddings if embeddings is not None else get_embeddings(settings)

    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma
        return Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
            persist_directory=settings.chroma_dir,
        )
    if settings.vector_store == "azure":
        from langchain_community.vectorstores import AzureSearch
        return AzureSearch(
            azure_search_endpoint=settings.azure_search_endpoint,
            azure_search_key=settings.azure_search_key,
            index_name=settings.azure_search_index,
            embedding_function=embeddings.embed_query,
        )
    raise ValueError(f"Unknown VECTOR_STORE: {settings.vector_store}")
