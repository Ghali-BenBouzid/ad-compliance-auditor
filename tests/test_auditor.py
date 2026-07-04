from unittest.mock import patch, MagicMock
import backend.src.graph.nodes as nodes


def _fake_llm_returning(content):
    msg = MagicMock()
    msg.content = content
    llm = MagicMock()
    llm.invoke.return_value = msg
    return llm


def test_pass_status_maps_through():
    llm = _fake_llm_returning('{"status": "PASS", "compliance_results": [], "final_report": "ok"}')
    vs = MagicMock()
    vs.similarity_search.return_value = []
    with patch("backend.src.graph.nodes.get_llm", return_value=llm), \
         patch("backend.src.graph.nodes.get_vector_store", return_value=vs):
        out = nodes.audit_content_node({"transcript": "hi", "ocr_text": []})
    assert out["final_status"] == "PASS", out


def test_no_transcript_skips():
    out = nodes.audit_content_node({"transcript": "", "ocr_text": []})
    assert out["final_status"] == "FAIL"


def test_bad_url_rejected():
    out = nodes.index_video_node({"video_url": "https://vimeo.com/123", "video_id": "v"})
    assert out["final_status"] == "FAIL"
    assert out["errors"]


if __name__ == "__main__":
    test_pass_status_maps_through()
    test_no_transcript_skips()
    test_bad_url_rejected()
    print("ok")
