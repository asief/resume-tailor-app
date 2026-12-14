from dotenv import load_dotenv
load_dotenv()

import hashlib
import os
import time
from collections import OrderedDict
from typing import Optional, TypedDict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

app = FastAPI(title="Resume Tailor - Phase 2 Multi-Agent")

# --- Model & Routing Configuration ---
GATEKEEPER_MODEL = os.getenv("GATEKEEPER_MODEL", "claude-haiku-5-5")
WRITER_MODEL = os.getenv("WRITER_MODEL", "claude-sonnet-5-5")
REVIEWER_MODEL = os.getenv("REVIEWER_MODEL", "claude-opus-5-5")
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "4"))

gatekeeper_llm = ChatAnthropic(model=GATEKEEPER_MODEL)
writer_llm = ChatAnthropic(model=WRITER_MODEL)
reviewer_llm = ChatAnthropic(model=REVIEWER_MODEL)

# --- In-Memory SHA-256 Cache (RAM) ---
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))  # 24 hours
CACHE_MAX_ITEMS = int(os.getenv("CACHE_MAX_ITEMS", "200"))
RESPONSE_CACHE: OrderedDict[str, tuple[float, dict]] = OrderedDict()


def make_cache_key(profile: str, jd: str) -> str:
    normalized = f"{GATEKEEPER_MODEL}|{WRITER_MODEL}|{REVIEWER_MODEL}|{profile.strip()}||{jd.strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_cached_result(key: str) -> Optional[dict]:
    entry = RESPONSE_CACHE.get(key)
    if not entry:
        return None
    created_at, payload = entry
    if time.time() - created_at > CACHE_TTL_SECONDS:
        RESPONSE_CACHE.pop(key, None)
        return None
    RESPONSE_CACHE.move_to_end(key)
    return payload


def set_cached_result(key: str, payload: dict) -> None:
    RESPONSE_CACHE[key] = (time.time(), payload)
    RESPONSE_CACHE.move_to_end(key)
    while len(RESPONSE_CACHE) > CACHE_MAX_ITEMS:
        RESPONSE_CACHE.popitem(last=False)


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


# --- 1. Graph State & Pydantic Schemas ---
class ResumeState(TypedDict):
    master_profile: str
    job_description: str
    is_fit: bool
    fit_score: int
    fit_reason: str
    draft_resume: str
    critique: str
    score: Optional[int]
    revisions: int
    best_resume: str
    best_score: int


class FitAssessment(BaseModel):
    fit_score: int = Field(
        ...,
        ge=1,
        le=100,
        description="Baseline role compatibility score from 1 to 100 before tailoring.",
    )
    is_fit: bool = Field(
        ...,
        description="True if the candidate has realistic core domain, functional, or technical overlap; False if fundamentally mismatched.",
    )
    reason: str = Field(
        ...,
        description="Clear 2-3 sentence explanation to the candidate explaining the alignment or why this role is not a realistic fit.",
    )


class ReviewFeedback(BaseModel):
    score: int = Field(
        ...,
        ge=1,
        le=100,
        description="Exact quality and JD alignment score from 1 to 100.",
    )
    critique: str = Field(
        ...,
        description="Specific, actionable feedback to improve keyword fit, impact, or strict factual grounding.",
    )


# --- 2. Gatekeeper, Writer & Reviewer Chains ---
gatekeeper_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a candid executive career advisor. Evaluate whether the candidate's Master Profile has realistic, "
        "transferable alignment with the Job Description BEFORE any resume rewriting happens.\n"
        "- Score 1-49 (is_fit=False): Completely different profession, missing mandatory domain/technical background, or huge seniority gap that honest tailoring cannot bridge.\n"
        "- Score 50-100 (is_fit=True): Solid core overlap or realistic adjacent pivot where tailoring will make a strong application.\n"
        "Be direct, constructive, and specific about missing core qualifications.",
    ),
    (
        "human",
        "MASTER PROFILE:\n{master_profile}\n\n"
        "JOB DESCRIPTION:\n{job_description}",
    ),
])
gatekeeper_chain = gatekeeper_prompt | gatekeeper_llm.with_structured_output(FitAssessment)

writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert executive resume writer. Tailor the Master Profile to the Job Description. "
        "CRITICAL RULE: Never invent companies, titles, dates, metrics, tools, or certifications that do not exist in the Master Profile. "
        "If Reviewer Critique is provided, address every point while keeping all facts strictly grounded in the Master Profile. "
        "Output clean, ATS-friendly Markdown only.",
    ),
    (
        "human",
        "MASTER PROFILE:\n{master_profile}\n\n"
        "JOB DESCRIPTION:\n{job_description}\n\n"
        "PREVIOUS DRAFT (if any):\n{draft_resume}\n\n"
        "REVIEWER CRITIQUE (if any):\n{critique}",
    ),
])
writer_chain = writer_prompt | writer_llm

reviewer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict hiring manager and ATS auditor. Compare the Tailored Resume against both the Master Profile and Job Description.\n"
        "Score from 1 to 100 (as an exact integer, e.g., 82 or 91) based on:\n"
        "1. Factual Grounding (deduct heavily if any skill, role, metric, or certification was fabricated beyond the Master Profile).\n"
        "2. JD Keyword & Qualification Alignment (how well key requirements and domain terms are surfaced).\n"
        "3. Executive Clarity & Impact (strong action verbs, clean Markdown structure).\n"
        "Provide concise, concrete critique for improving the next revision.",
    ),
    (
        "human",
        "MASTER PROFILE:\n{master_profile}\n\n"
        "JOB DESCRIPTION:\n{job_description}\n\n"
        "TAILORED RESUME DRAFT:\n{draft_resume}",
    ),
])
reviewer_chain = reviewer_prompt | reviewer_llm.with_structured_output(ReviewFeedback)


# --- 3. LangGraph Nodes & Routing ---
async def gatekeeper_node(state: ResumeState) -> dict:
    assessment: FitAssessment = await gatekeeper_chain.ainvoke({
        "master_profile": state["master_profile"],
        "job_description": state["job_description"],
    })
    is_fit = assessment.is_fit and assessment.fit_score >= 50
    return {
        "is_fit": is_fit,
        "fit_score": assessment.fit_score,
        "fit_reason": assessment.reason,
    }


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


async def reviewer_node(state: ResumeState) -> dict:
    feedback: ReviewFeedback = await reviewer_chain.ainvoke({
        "master_profile": state["master_profile"],
        "job_description": state["job_description"],
        "draft_resume": state["draft_resume"],
    })
    prev_best = state.get("best_score", 0)
    if feedback.score >= prev_best:
        best_score = feedback.score
        best_resume = state["draft_resume"]
    else:
        best_score = prev_best
        best_resume = state.get("best_resume", state["draft_resume"])

    return {
        "score": feedback.score,
        "critique": feedback.critique,
        "best_score": best_score,
        "best_resume": best_resume,
    }


def route_after_gatekeeper(state: ResumeState) -> str:
    return "writer" if state.get("is_fit", False) else END


def should_continue(state: ResumeState) -> str:
    if (state.get("score") or 0) >= 90 or state.get("revisions", 0) >= MAX_REVISIONS:
        return END
    return "writer"


workflow = StateGraph(ResumeState)
workflow.add_node("gatekeeper", gatekeeper_node)
workflow.add_node("writer", writer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("gatekeeper")
workflow.add_conditional_edges("gatekeeper", route_after_gatekeeper, {"writer": "writer", END: END})
workflow.add_edge("writer", "reviewer")
workflow.add_conditional_edges("reviewer", should_continue, {"writer": "writer", END: END})

resume_graph = workflow.compile()


# --- 4. FastAPI Endpoints ---
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "phase": 2,
        "gatekeeper_model": GATEKEEPER_MODEL,
        "writer_model": WRITER_MODEL,
        "reviewer_model": REVIEWER_MODEL,
        "target_score": 90,
        "max_revisions": MAX_REVISIONS,
        "cache_entries": len(RESPONSE_CACHE),
    }


@app.post("/tailor-resume")
async def tailor_resume(
    master_profile_file: Optional[UploadFile] = File(None),
    master_profile_text: Optional[str] = Form(None),
    job_description_file: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None),
):
    try:
        profile = (
            (await master_profile_file.read()).decode("utf-8", errors="replace")
            if master_profile_file and master_profile_file.filename
            else (master_profile_text or "")
        )
        jd = (
            (await job_description_file.read()).decode("utf-8", errors="replace")
            if job_description_file and job_description_file.filename
            else (job_description_text or "")
        )

        if not profile.strip() or not jd.strip():
            raise HTTPException(status_code=400, detail="Both Master Profile and Job Description are required.")

        cache_key = make_cache_key(profile, jd)
        cached = get_cached_result(cache_key)
        if cached is not None:
            return {**cached, "cached": True}

        final_state = await resume_graph.ainvoke({
            "master_profile": profile,
            "job_description": jd,
            "is_fit": False,
            "fit_score": 0,
            "fit_reason": "",
            "draft_resume": "",
            "critique": "",
            "score": None,
            "revisions": 0,
            "best_resume": "",
            "best_score": 0,
        })

        result_payload = {
            "is_fit": final_state["is_fit"],
            "fit_score": final_state["fit_score"],
            "fit_reason": final_state["fit_reason"],
            "tailored_resume": final_state["best_resume"] or final_state["draft_resume"],
            "score": final_state["best_score"] or final_state["score"],
            "revisions": final_state["revisions"],
            "critique": final_state["critique"],
        }
        set_cached_result(cache_key, result_payload)

        return {**result_payload, "cached": False}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")


app.mount("/", StaticFiles(directory="static", html=True), name="static")