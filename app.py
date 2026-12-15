from dotenv import load_dotenv
load_dotenv()

import hashlib
import os
import time
from collections import OrderedDict
from typing import Optional, TypedDict

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from supabase import Client, ClientOptions, create_client

app = FastAPI(title="Resume Tailor - Multi-User Engine")

# --- Supabase Configuration ---
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")

# --- Model & Routing Configuration ---
GATEKEEPER_MODEL = os.getenv("GATEKEEPER_MODEL", "claude-haiku-5-5")
WRITER_MODEL = os.getenv("WRITER_MODEL", "claude-sonnet-5-5")
REVIEWER_MODEL = os.getenv("REVIEWER_MODEL", "claude-opus-5-5")
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "4"))
USE_ANTHROPIC_CACHE = os.getenv("USE_ANTHROPIC_CACHE", "true").lower() == "true"

gatekeeper_llm = ChatAnthropic(model=GATEKEEPER_MODEL)
writer_llm = ChatAnthropic(model=WRITER_MODEL)
reviewer_llm = ChatAnthropic(model=REVIEWER_MODEL)

# --- Layer 1: In-Memory SHA-256 Response Cache (Exact Master + JD Match) ---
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


# --- Layer 2: Anthropic Prompt Caching Helper ---
def build_cached_system_message(role_instructions: str, master_profile: str) -> SystemMessage:
    profile_block: dict = {
        "type": "text",
        "text": f"MASTER PROFILE (STATIC SOURCE OF TRUTH):\n{master_profile.strip()}",
    }
    if USE_ANTHROPIC_CACHE:
        profile_block["cache_control"] = {"type": "ephemeral"}

    return SystemMessage(
        content=[
            {"type": "text", "text": role_instructions},
            profile_block,
        ]
    )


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


# --- Auth Dependency: Verify Supabase JWT & Return User-Scoped DB Client ---
def get_authenticated_user(authorization: Optional[str] = Header(None)) -> tuple[str, Client]:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise HTTPException(
            status_code=500,
            detail="SUPABASE_URL and SUPABASE_ANON_KEY are not configured on the server.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Please log in first (missing Authorization header).")

    jwt_token = authorization.split(" ", 1)[1].strip()
    user_client = create_client(
        SUPABASE_URL,
        SUPABASE_ANON_KEY,
        options=ClientOptions(headers={"Authorization": f"Bearer {jwt_token}"}),
    )
    try:
        user_resp = user_client.auth.get_user(jwt_token)
        if not user_resp or not user_resp.user:
            raise HTTPException(status_code=401, detail="Invalid or expired login session.")
        return user_resp.user.id, user_client
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Authentication failed: {str(e)}")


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
    fit_score: int = Field(..., ge=1, le=100)
    is_fit: bool = Field(...)
    reason: str = Field(...)


class ReviewFeedback(BaseModel):
    score: int = Field(..., ge=1, le=100)
    critique: str = Field(...)


class ProfileUpdate(BaseModel):
    master_profile: str


# --- 2. System Prompts & Structured Chains ---
GATEKEEPER_INSTRUCTIONS = (
    "You are a candid executive career advisor. Evaluate whether the candidate's Master Profile has realistic, "
    "transferable alignment with the Job Description BEFORE any resume rewriting happens.\n"
    "- Score 1-49 (is_fit=False): Completely different profession, missing mandatory domain/technical background, "
    "or huge seniority gap that honest tailoring cannot bridge.\n"
    "- Score 50-100 (is_fit=True): Solid core overlap or realistic adjacent pivot where tailoring will make a strong application.\n"
    "Be direct, constructive, and specific about missing core qualifications."
)

WRITER_INSTRUCTIONS = (
    "You are an expert executive resume writer. Tailor the Master Profile to the Job Description. "
    "CRITICAL RULE: Never invent companies, titles, dates, metrics, tools, or certifications that do not exist in the Master Profile, "
    "and follow every constraint listed in the Master Profile notes. "
    "If Reviewer Critique is provided, address every point while keeping all facts strictly grounded in the Master Profile. "
    "Output clean, ATS-friendly Markdown only."
)

REVIEWER_INSTRUCTIONS = (
    "You are a strict hiring manager and ATS auditor. Compare the Tailored Resume against both the Master Profile and Job Description.\n"
    "Score from 1 to 100 (as an exact integer, e.g., 82 or 91) based on:\n"
    "1. Factual Grounding (deduct heavily if any skill, role, metric, constraint, or certification was fabricated or violated beyond the Master Profile).\n"
    "2. JD Keyword & Qualification Alignment (how well key requirements and domain terms are surfaced).\n"
    "3. Executive Clarity & Impact (strong action verbs, clean Markdown structure).\n"
    "Provide concise, concrete critique for improving the next revision."
)

structured_gatekeeper = gatekeeper_llm.with_structured_output(FitAssessment)
structured_reviewer = reviewer_llm.with_structured_output(ReviewFeedback)


# --- 3. LangGraph Nodes & Routing ---
async def gatekeeper_node(state: ResumeState) -> dict:
    messages = [
        build_cached_system_message(GATEKEEPER_INSTRUCTIONS, state["master_profile"]),
        HumanMessage(content=f"JOB DESCRIPTION:\n{state['job_description']}"),
    ]
    assessment: FitAssessment = await structured_gatekeeper.ainvoke(messages)
    is_fit = assessment.is_fit and assessment.fit_score >= 50
    return {
        "is_fit": is_fit,
        "fit_score": assessment.fit_score,
        "fit_reason": assessment.reason,
    }


async def writer_node(state: ResumeState) -> dict:
    is_revision = bool(state.get("draft_resume"))
    messages = [
        build_cached_system_message(WRITER_INSTRUCTIONS, state["master_profile"]),
        HumanMessage(
            content=(
                f"JOB DESCRIPTION:\n{state['job_description']}\n\n"
                f"PREVIOUS DRAFT (if any):\n{state.get('draft_resume', 'None (first draft)')}\n\n"
                f"REVIEWER CRITIQUE (if any):\n{state.get('critique', 'None (first draft)')}"
            )
        ),
    ]
    result = await writer_llm.ainvoke(messages)
    return {
        "draft_resume": extract_text(result.content),
        "revisions": state.get("revisions", 0) + (1 if is_revision else 0),
    }


async def reviewer_node(state: ResumeState) -> dict:
    messages = [
        build_cached_system_message(REVIEWER_INSTRUCTIONS, state["master_profile"]),
        HumanMessage(
            content=(
                f"JOB DESCRIPTION:\n{state['job_description']}\n\n"
                f"TAILORED RESUME DRAFT:\n{state['draft_resume']}"
            )
        ),
    ]
    feedback: ReviewFeedback = await structured_reviewer.ainvoke(messages)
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
        "supabase_configured": bool(SUPABASE_URL and SUPABASE_ANON_KEY),
        "gatekeeper_model": GATEKEEPER_MODEL,
        "writer_model": WRITER_MODEL,
        "reviewer_model": REVIEWER_MODEL,
        "anthropic_prompt_caching": USE_ANTHROPIC_CACHE,
        "response_cache_entries": len(RESPONSE_CACHE),
    }


@app.get("/config")
async def public_config():
    return {
        "supabase_url": SUPABASE_URL,
        "supabase_anon_key": SUPABASE_ANON_KEY,
    }


@app.get("/me/profile")
async def get_my_profile(auth=Depends(get_authenticated_user)):
    user_id, db = auth
    resp = db.table("user_profiles").select("master_profile, updated_at").eq("user_id", user_id).execute()
    if resp.data and len(resp.data) > 0:
        return {
            "master_profile": resp.data[0]["master_profile"],
            "updated_at": resp.data[0]["updated_at"],
        }
    return {"master_profile": "", "updated_at": None}


@app.post("/me/profile")
async def save_my_profile(payload: ProfileUpdate, auth=Depends(get_authenticated_user)):
    user_id, db = auth
    db.table("user_profiles").upsert(
        {"user_id": user_id, "master_profile": payload.master_profile}
    ).execute()
    return {"status": "saved"}


@app.post("/tailor-resume")
async def tailor_resume(
    master_profile_file: Optional[UploadFile] = File(None),
    master_profile_text: Optional[str] = Form(None),
    job_description_file: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None),
    auth=Depends(get_authenticated_user),
):
    user_id, db = auth
    try:
        profile = (
            (await master_profile_file.read()).decode("utf-8", errors="replace")
            if master_profile_file and master_profile_file.filename
            else (master_profile_text or "")
        )
        # Fallback to saved Supabase Master Profile if none was sent in the form
        if not profile.strip():
            resp = db.table("user_profiles").select("master_profile").eq("user_id", user_id).execute()
            if resp.data and len(resp.data) > 0:
                profile = resp.data[0]["master_profile"]

        jd = (
            (await job_description_file.read()).decode("utf-8", errors="replace")
            if job_description_file and job_description_file.filename
            else (job_description_text or "")
        )

        if not profile.strip():
            raise HTTPException(
                status_code=400,
                detail="No Master Profile found. Please paste or upload your Master Experience and click 'Save Master Profile'.",
            )
        if not jd.strip():
            raise HTTPException(status_code=400, detail="Job Description is required.")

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