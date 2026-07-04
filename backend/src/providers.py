from backend.src.config import Settings


def get_llm(settings: Settings | None = None, **kwargs):
    from langchain.chat_models import init_chat_model
    settings = settings or Settings.from_env()
    kwargs.setdefault("temperature", 0.0)
    return init_chat_model(settings.llm_model, **kwargs)


def get_embeddings(settings: Settings | None = None):
    from langchain.embeddings import init_embeddings
    settings = settings or Settings.from_env()
    return init_embeddings(settings.embeddings_model)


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
