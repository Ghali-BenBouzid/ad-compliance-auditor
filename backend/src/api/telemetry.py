import os
import logging

logger = logging.getLogger("warden.telemetry")


def setup_telemetry() -> None:
    """LangSmith tracing is automatic when its env vars are set; this only logs status.

    Enable by exporting LANGCHAIN_TRACING_V2=true and LANGSMITH_API_KEY.
    """
    enabled = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
    if enabled:
        logger.info("LangSmith tracing ENABLED (project=%s)", os.getenv("LANGCHAIN_PROJECT", "default"))
    else:
        logger.info("LangSmith tracing disabled (set LANGCHAIN_TRACING_V2=true and LANGSMITH_API_KEY to enable)")
