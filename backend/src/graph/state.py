import operator
from typing import Annotated, List, Dict, Optional, Any, TypedDict

# this class defines the schema for a single compliance result
class ComplianceIssue(TypedDict):
    category : str  # --> what kind of issue is it ?
    description : str   # --> details of the issue
    severity : str  # --> CRITICAL | WARNING


class VideoAuditState(TypedDict):
    """
    State describing the data flowing in a LangGraph graph
    """
    #inputs:
    video_url : str
    video_id : str

    #ingestion and extraction
    local_file_path : Optional[str]
    transcript : Optional[str]  # extracted speech-to-text 
    ocr_text : List[str]    # extracted text present on the video frames
    video_metadata : Dict[str, Any] # {"duration": 12, "resolution": "1080p"}

    # analysis output
    compliance_results : Annotated[List[ComplianceIssue], operator.add] # compliance issues are appended as the agent identifies more of them

    # final deliverables
    final_status : Optional[str]    # PASS | FAIL
    final_report: Optional[str] # report detailing the issues

    # system observability
    errors : Annotated[List[str], operator.add]  # list of system level crashes

