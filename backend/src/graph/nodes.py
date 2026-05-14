import json
import os
import logging
import re
from typing import Dict, Any, List

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import AzureSearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# import state schema
from backend.src.graph.state import VideoAuditState, ComplianceIssue

# import service
from backend.src.services.video_indexer import VideoIndexerService

# configure the logger
logger = logging.getLogger("rag-compliance")
logging.basicConfig(level=logging.INFO)


# NODE 1 : Indexer
def index_video_node(state: VideoAuditState) -> Dict[str, Any]:
    """
    Downloads the YouTube video from the url
    Uploads it to Azure AI Video Indexer
    Extracts insights from it
    """

    video_url = state.get("video_url")
    video_id_input = state.get("video_id", "vid_demo")

    logger.info(f"---- [NODE: Indexer] Processing : {video_url} ----")

    local_filename = "temp_audit_video.mp4"

    try:
        vi_service = VideoIndexerService()
        # download
        if "youtube.com" or "youtu.be" in video_url:
            local_path = vi_service.download_youtube_video(video_url, output_path=local_filename)
        else:
            raise Exception("Please provide a valid YouTube URL.")
        
        # upload
        azure_video_id = vi_service.upload_video(local_path, video_name=video_id_input)
        logger.info(f"Upload Succes. Azure ID : {azure_video_id}")

        #  cleanup
        if os.path.exists(local_path):
            os.remove(local_path)

        # wait for processing...
        raw_insights = vi_service.wait_for_processing(azure_video_id)

        # extract
        clean_data = vi_service.extract_data(raw_insights)
        logger.info("---- [NODE: Indexer] Extraction Complete ----")
        
        return clean_data
        
    except Exception as e:
        logger.error(f"Video Indexer Failed : {e}")
        return {
            "errors": [str(e)],
            "final_status": "FAIL",
            "ocr_text": [],
            "transcript": ""
        }
    
# NODE 2: Auditor
def audit_content_node(state: VideoAuditState) -> Dict[str, Any]:
    """
    Performs RAG to audit the video content and identifies violations if any are present
    """

    logger.info(f"---- [NODE: Auditor] Querying LLM and Knowledge Base ----")

    # Retrieving transcript and ocr from the state transferred by NODE 1
    transcript = state.get("transcript", "")
    if not transcript:
        logger.warning("No transcript available, Skipping audit......")
        return {
            "final_status": "FAIL",
            "final_report": "Audit skipped because video processing failed (No transcript)"
        }
 
    ocr_text = state.get("ocr_text", [])

    # Initializing clients
    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0.0,
    )

    embeddings = AzureOpenAIEmbeddings(
            model=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )

    vector_store = AzureSearch(
        azure_search_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        azure_search_key=os.getenv("AZURE_SEARCH_API_KEY"),
        index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
        embedding_function=embeddings.embed_query
    )

    # RAG
    query_text = f"{transcript} {''.join(ocr_text)}"
    docs = vector_store.similarity_search(query_text, k=3)
    retrieved_rules = "\n\n".join([doc.page_content for doc in docs])

    system_prompt = f"""
        You are a senior brand compliance auditor.
        OFFICIAL REGULATORY RULES:
        {retrieved_rules}
        INSTRUCTIONS:
        1. Analyse the trancript and OCR text below
        2. Identify ANY violations of the rules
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
        ON-SCREN-TEXT (OCR): {ocr_text}
        """
    
    try:
        response = llm.invoke(
            [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
            ]
        )

        content = response.content
        if "```" in content:
            # Regex to find JSON inside code blocks
            content = re.search(r"```(?:json)?(.*?)```", content, re.DOTALL).group(1)
        audit_data = json.loads(content.strip())

        return {
            "compliance_results": audit_data.get("compliance_results", []),
            "final_status": audit_data.get("final_status", "FAIL"),
            "final_report": audit_data.get("final_report", "No report generated.")
        }

    except Exception as e:
        logger.error(f"System Error in Auditor Node : {str(e)}")
        logger.error(f"Raw LLM response: {response.content if response in locals() else 'None'}")
        return {
            "errors": [str(e)],
            "final_status": "FAIL"
        }

