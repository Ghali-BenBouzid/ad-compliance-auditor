import json
import logging
import re
from typing import Any, Dict

from langchain_core.messages import SystemMessage, HumanMessage

from backend.src.graph.state import VideoAuditState
from backend.src.providers import get_llm, get_vector_store
from backend.src.transcript import get_transcript_provider

logger = logging.getLogger("warden.nodes")

_YT_HOSTS = ("youtube.com", "youtu.be")


def index_video_node(state: VideoAuditState) -> Dict[str, Any]:
    """Extract transcript + on-screen text from the video via the configured provider."""
    video_url = state.get("video_url", "")
    logger.info("---- [NODE: Indexer] Processing: %s ----", video_url)

    if not any(host in video_url for host in _YT_HOSTS):
        return {
            "errors": ["Please provide a valid YouTube URL."],
            "final_status": "FAIL",
            "ocr_text": [],
            "transcript": "",
        }

    try:
        provider = get_transcript_provider()
        insights = provider.get_insights(video_url)
        logger.info("---- [NODE: Indexer] Extraction complete ----")
        return insights
    except Exception as e:
        logger.error("Transcript extraction failed: %s", e)
        return {"errors": [str(e)], "final_status": "FAIL", "ocr_text": [], "transcript": ""}


def audit_content_node(state: VideoAuditState) -> Dict[str, Any]:
    """RAG audit: retrieve compliance rules and ask the LLM for a PASS/FAIL verdict."""
    logger.info("---- [NODE: Auditor] Querying LLM and knowledge base ----")

    transcript = state.get("transcript", "")
    if not transcript:
        logger.warning("No transcript available, skipping audit")
        return {
            "final_status": "FAIL",
            "final_report": "Audit skipped because video processing failed (no transcript).",
        }

    ocr_text = state.get("ocr_text", [])
    llm = get_llm()
    vector_store = get_vector_store()

    query_text = f"{transcript} {' '.join(ocr_text)}"
    docs = vector_store.similarity_search(query_text, k=3)
    retrieved_rules = "\n\n".join(doc.page_content for doc in docs)

    system_prompt = f"""
        You are a senior brand compliance auditor.
        OFFICIAL REGULATORY RULES:
        {retrieved_rules}
        INSTRUCTIONS:
        1. Analyse the transcript and OCR text below.
        2. Identify ANY violations of the rules.
        3. Return strictly a JSON in the following format:
        {{
        "compliance_results": [
            {{
                "category": "Claim Validation",
                "severity": "CRITICAL",
                "description": "Explanation of the violation..."
            }}
        ],
        "status": "FAIL",
        "final_report": "Summary of findings..."
        }}

        If no violations are found, set "status" to "PASS" and "compliance_results" to [].
        """

    user_message = f"""
        VIDEO_METADATA: {state.get("video_metadata", {})}
        TRANSCRIPT: {transcript}
        ON-SCREEN-TEXT (OCR): {ocr_text}
        """

    response = None
    try:
        response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_message)])
        content = response.content
        if "```" in content:
            content = re.search(r"```(?:json)?(.*?)```", content, re.DOTALL).group(1)
        audit_data = json.loads(content.strip())
        return {
            "compliance_results": audit_data.get("compliance_results", []),
            "final_status": audit_data.get("status", "FAIL"),
            "final_report": audit_data.get("final_report", "No report generated."),
        }
    except Exception as e:
        logger.error("Auditor node error: %s", e)
        logger.error("Raw LLM response: %s", response.content if response is not None else "None")
        return {"errors": [str(e)], "final_status": "FAIL"}
