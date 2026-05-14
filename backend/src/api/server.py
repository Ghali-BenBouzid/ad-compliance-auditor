import uuid
import logging
from fastapi import FastAPI, HTTPException

from pydantic import BaseModel
from typing import List

from dotenv import load_dotenv
load_dotenv(override=True)

from backend.src.api.telemetry import setup_telemetry
setup_telemetry()

from backend.src.graph.workflow import app as compliance_workflow

# setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("api-server")

class ComplianceIssue(BaseModel):
    category : str
    description : str
    severity : str

class AuditRequest(BaseModel):
    video_url: str

class AuditResponse(BaseModel):
    session_id: str
    video_id: str
    status: str
    final_report: str
    compliance_results: List[ComplianceIssue]


app = FastAPI(
    title="Compliance Agent App",
    description="API for auditing YouTube video content against the compliance rules.",
    version="1.0.0"
)

@app.post("/audit", response_model=AuditResponse)
async def audit_video(request: AuditRequest):
    """
    Main API endpoint that triggers the compliance audit workflow.
    
    HTTP Method: POST
    URL: http://localhost:8000/audit
    
    Request Body:
    {
        "video_url": "https://youtu.be/abc123"
    }
    
    Response: AuditResponse object (defined above)
    
    Process:
    1. Generate unique session ID
    2. Prepare input for LangGraph workflow
    3. Invoke the graph (Indexer → Auditor)
    4. Return formatted results
    """

    session_id = str(uuid.uuid4())
    
    video_id_short = f"vid_{session_id[:8]}"
    logger.info(f"Received Audit Request: {request.video_url} (Session: {session_id})")
    initial_inputs = {
        "video_url": request.video_url,
        "video_id": video_id_short,
        "compliance_results": [],
        "errors": []
    }

    try:
        final_state = compliance_workflow.invoke(initial_inputs)
        return AuditResponse(
            session_id=session_id,
            video_id=final_state.get("video_id"),
            
            status=final_state.get("final_status", "UNKNOWN"),
            
            final_report=final_state.get("final_report", "No report generated."),
            
            compliance_results=final_state.get("compliance_results", [])
        )

    except Exception as e:
        logger.error(f"Audit Failed: {str(e)}")
        
        raise HTTPException(
            status_code=500,
            detail=f"Workflow Execution Failed: {str(e)}"
        )


@app.get("/health")
def health_check():
    """
    Simple endpoint to verify the API is running.
    """
    return {"status": "healthy", "service": "Brand Guardian AI"}