import json
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

SAMPLE = Path(__file__).parent / "demo" / "sample_audit.json"

st.set_page_config(page_title="Warden - Compliance Auditor", page_icon="🛡️", layout="centered")
st.title("🛡️ Warden")
st.caption("Provider-agnostic RAG agent that audits video content for regulatory and brand compliance.")


def render_result(result: dict) -> None:
    status = result.get("final_status", "UNKNOWN")
    (st.error if status == "FAIL" else st.success)(f"Status: {status}")
    st.subheader("Summary")
    st.write(result.get("final_report", "No report."))
    st.subheader("Violations")
    issues = result.get("compliance_results", [])
    if not issues:
        st.write("No violations found.")
    for issue in issues:
        st.markdown(f"- **[{issue.get('severity')}] {issue.get('category')}** - {issue.get('description')}")


st.subheader("Try it")
if st.button("See a sample audit (no API key needed)"):
    render_result(json.loads(SAMPLE.read_text()))

st.divider()
st.subheader("Run a live audit")
st.caption("Uses the lightweight YouTube-transcript provider. Bring your own OpenAI key; it is used only for this request.")
url = st.text_input("YouTube URL")
key = st.text_input("OpenAI API key", type="password")

if st.button("Run live audit", disabled=not (url and key)):
    import os
    os.environ["OPENAI_API_KEY"] = key
    os.environ["TRANSCRIPT_PROVIDER"] = "youtube"
    os.environ["VECTOR_STORE"] = "chroma"
    from backend.src.graph.workflow import app as workflow
    with st.spinner("Auditing..."):
        session_id = str(uuid.uuid4())
        final_state = workflow.invoke({
            "video_url": url,
            "video_id": f"vid_{session_id[:8]}",
            "compliance_results": [],
            "errors": [],
        })
    render_result(final_state)
    # ponytail: the live path assumes the Chroma index already exists on the host (built at deploy time by running `index_documents`). It reuses the persisted `.chroma` dir.
