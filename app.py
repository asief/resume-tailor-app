from typing import TypedDict
from langgraph.graph import StateGraph, END

# 1. Shared Memory (State) passed between every agent
class ResumeState(TypedDict):
    master_profile: str
    job_description: str
    draft_resume: str
    critique: str
    score: int
    revisions: int

# 2. Node 1: The Writer Agent
async def writer_node(state: ResumeState) -> dict:
    is_revision = bool(state.get("draft_resume"))
    result = await writer_chain.ainvoke({
        "master_profile": state["master_profile"],
        "job_description": state["job_description"],
        "draft_resume": state.get("draft_resume", "None (first draft)"),
        "critique": state.get("critique", "None (first draft)"),
    })
    return {
        "draft_resume": extract_text(result.content),
        "revisions": state.get("revisions", 0) + (1 if is_revision else 0),
    }

# 3. Node 2: The Reviewer Agent
async def reviewer_node(state: ResumeState) -> dict:
    feedback: ReviewFeedback = await reviewer_chain.ainvoke({
        "master_profile": state["master_profile"],
        "job_description": state["job_description"],
        "draft_resume": state["draft_resume"],
    })
    return {
        "score": feedback.score,
        "critique": feedback.critique,
    }

# 4. Conditional Router (The Decision Gate)
def should_continue(state: ResumeState) -> str:
    if state.get("score", 0) >= 8 or state.get("revisions", 0) >= 2:
        return END
    return "writer"

# 5. Wiring the Graph
workflow = StateGraph(ResumeState)
workflow.add_node("writer", writer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("writer")
workflow.add_edge("writer", "reviewer")
workflow.add_conditional_edges("reviewer", should_continue, {"writer": "writer", END: END})

resume_graph = workflow.compile()