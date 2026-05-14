"""
This module defines the DAG used to orchestrate the compliance audit process.

Graph structure:
START -> index_video_node ->  audit_content_node -> END
"""

from langgraph.graph import StateGraph, START, END

from backend.src.graph.state import VideoAuditState
from backend.src.graph.nodes import (
    index_video_node,
    audit_content_node
)

def create_graph():
    """
    Constructs and compile the LangGraph workflow.

    Returns:
        CompiledStateGraph: Compiled workflow, can be invoked, streamed, batched and run
    """

    # initializing the graph with the state schema
    builder = StateGraph(VideoAuditState)

    # adding nodes
    builder.add_node("indexer", index_video_node)
    builder.add_node("auditor", audit_content_node)

    # adding edges
    builder.add_edge(START, "indexer")
    builder.add_edge("indexer", "auditor")
    builder.add_edge("auditor", END)

    # compiling
    app = builder.compile()

    return app

# exposing the workflow
app = create_graph()