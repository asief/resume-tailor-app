import hashlib
import io
import json
import os
import re
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer
from supabase import Client, ClientOptions, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

MAX_REVISIONS = 2  # Reduced to 2 loops for faster turnaround
PASS_SCORE_THRESHOLD = 85

app = FastAPI(title="Resume Tailor Multi-Agent Engine")

# Ensure static directory exists and mount it
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# In-memory exact-match cache for identical (master_profile + job_description) pairs
RESULT_CACHE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ProfileUpdate(BaseModel):
    master_profile: str


class PdfRequest(BaseModel):
    resume_markdown: str
    filename: str = "Tailored_Resume.pdf"


class GatekeeperOutput(BaseModel):
    is_fit: bool = Field(description="True if candidate meets core domain/seniority requirements, False otherwise.")
    fit_score: int = Field(description="Baseline role fit score from 0 to 100.")
    fit_reason: str = Field(description="Concise explanation of fit or critical missing requirements.")


class ReviewerOutput(BaseModel):
    score: int = Field(description="Overall ATS and factual grounding score from 0 to 100.")
    critique: str = Field(description="Actionable feedback to improve keyword alignment, metrics, or grounding.")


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


# ---------------------------------------------------------------------------
# Helpers: Caching, Text Extraction & PDF Rendering
# ---------------------------------------------------------------------------
def make_cache_key(profile: str, jd: str) -> str:
    normalized = f"{profile.strip()}|||{jd.strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_cached_result(cache_key: str) -> Optional[dict[str, Any]]:
    return RESULT_CACHE.get(cache_key)


def set_cached_result(cache_key: str, payload: dict[str, Any]) -> None:
    if len(RESULT_CACHE) > 200:
        oldest_key = next(iter(RESULT_CACHE))
        RESULT_CACHE.pop(oldest_key, None)
    RESULT_CACHE[cache_key] = payload


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content or "")


def markdown_to_pdf_bytes(md_text: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "ResumeName",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        spaceAfter=2,
        textColor="#0f172a",
    )
    contact_style = ParagraphStyle(
        "ResumeContact",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        spaceAfter=8,
        textColor="#334155",
    )
    h2_style = ParagraphStyle(
        "ResumeSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        spaceBefore=10,
        spaceAfter=3,
        textColor="#1e3a8a",
    )
    h3_style = ParagraphStyle(
        "ResumeRole",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        spaceBefore=6,
        spaceAfter=2,
        textColor="#0f172a",
    )
    body_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        spaceAfter=3,
        textColor="#1e293b",
    )
    bullet_style = ParagraphStyle(
        "ResumeBullet",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=2.5,
    )

    def format_inline(text: str) -> str:
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
        return text

    story = []
    lines = md_text.splitlines()
    saw_h1 = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 3))
            continue

        if line.startswith("# "):
            saw_h1 = True
            story.append(Paragraph(format_inline(line[2:].strip()), name_style))
        elif line.startswith("## "):
            story.append(Paragraph(format_inline(line[3:].strip().upper()), h2_style))
            story.append(HRFlowable(width="100%", thickness=0.6, color="#cbd5e1", spaceBefore=0, spaceAfter=4))
        elif line.startswith("### "):
            story.append(Paragraph(format_inline(line[4:].strip()), h3_style))
        elif line.startswith("- ") or line.startswith("* "):
            bullet_text = format_inline(line[2:].strip())
            story.append(Paragraph(f"•  {bullet_text}", bullet_style))
        else:
            style_to_use = contact_style if saw_h1 and len(story) <= 2 else body_style
            story.append(Paragraph(format_inline(line), style_to_use))

    if not story:
        story.append(Paragraph("Empty resume content.", body_style))

    doc.build(story)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Supabase JWT Verification Dependency
# ---------------------------------------------------------------------------
def get_authenticated_user(authorization: Optional[str] = Header(None)) -> tuple[str, Client]:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise HTTPException(status_code=500, detail="Server missing SUPABASE_URL or SUPABASE_ANON_KEY.")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header.")

    jwt_token = authorization.split(" ", 1)[1].strip()
    if not jwt_token:
        raise HTTPException(status_code=401, detail="Empty bearer token.")

    try:
        user_client = create_client(
            SUPABASE_URL,
            SUPABASE_ANON_KEY,
            options=ClientOptions(headers={"Authorization": f"Bearer {jwt_token}"}),
        )
        user_resp = user_client.auth.get_user(jwt_token)
        if not user_resp or not user_resp.user:
            raise HTTPException(status_code=401, detail="Invalid or expired session token.")
        return user_resp.user.id, user_client
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Authentication failed: {str(e)}")


# ---------------------------------------------------------------------------
# LangGraph 3-Agent Pipeline (Gatekeeper -> Writer <-> Reviewer)
# ---------------------------------------------------------------------------
gatekeeper_llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",
    temperature=0,
    max_tokens=512,
).with_structured_output(GatekeeperOutput)

writer_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.2,
    max_tokens=3000,
    streaming=True,
)

reviewer_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0,
    max_tokens=1024,
).with_structured_output(ReviewerOutput)


GATEKEEPER_SYSTEM = (
    "You are an expert technical recruiter and ATS screening gatekeeper. "
    "Compare the candidate's Master Profile against the Job Description. "
    "Determine whether the candidate has a realistic baseline fit (fit_score >= 55) "
    "without fabricating skills, degrees, or years of experience."
)

WRITER_SYSTEM = (
    "You are an executive resume writer and ATS optimization specialist. "
    "Create a tailored, single-page or concise two-page Markdown resume strictly grounded in the candidate's Master Profile. "
    "RULES:\n"
    "1. NEVER invent employers, job titles, dates, metrics, or certifications not present in the Master Profile.\n"
    "2. Respect any explicit constraints written inside the Master Profile (such as forbidden titles or framing rules).\n"
    "3. Mirror high-priority keywords and terminology from the Job Description naturally.\n"
    "4. Output clean, well-structured Markdown only (# Name, contact line, ## Sections, ### Role | Company, bullet points). "
    "Do NOT wrap output in ```markdown fences or add conversational commentary."
)

REVIEWER_SYSTEM = (
    "You are a strict ATS and factual-grounding auditor. "
    "Compare the Draft Resume against both the Master Profile and the Job Description. "
    "Deduct points heavily if ANY fact, title, metric, or skill in the Draft Resume is not supported by the Master Profile, "
    "or if major JD keywords from the Master Profile were missed. "
    "Provide a score (0-100) and concise, actionable revision instructions."
)


async def gatekeeper_node(state: ResumeState) -> dict[str, Any]:
    cached_context = [
        {
            "type": "text",
            "text": f"MASTER PROFILE:\n{state['master_profile']}",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"JOB DESCRIPTION:\n{state['job_description']}",
            "cache_control": {"type": "ephemeral"},
        },
    ]
    result: GatekeeperOutput = await gatekeeper_llm.ainvoke(
        [
            SystemMessage(content=GATEKEEPER_SYSTEM),
            HumanMessage(content=cached_context),
        ]
    )
    return {
        "is_fit": result.is_fit and result.fit_score >= 55,
        "fit_score": result.fit_score,
        "fit_reason": result.fit_reason,
    }


def route_after_gatekeeper(state: ResumeState) -> str:
    return "writer" if state.get("is_fit") else END


async def writer_node(state: ResumeState) -> dict[str, Any]:
    revisions = state.get("revisions", 0)
    critique = state.get("critique", "")

    instruction = (
        "Generate the initial tailored resume in clean Markdown."
        if not critique
        else f"Revise the previous draft resume to resolve every point in this Reviewer critique:\n{critique}\n\nPREVIOUS DRAFT:\n{state['draft_resume']}"
    )

    human_blocks = [
        {
            "type": "text",
            "text": f"MASTER PROFILE:\n{state['master_profile']}",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"JOB DESCRIPTION:\n{state['job_description']}",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": instruction,
        },
    ]

    response = await writer_llm.ainvoke(
        [
            SystemMessage(content=WRITER_SYSTEM),
            HumanMessage(content=human_blocks),
        ]
    )
    draft = extract_text(response.content).strip()
    return {
        "draft_resume": draft,
        "revisions": revisions + (1 if critique else 0),
    }


async def reviewer_node(state: ResumeState) -> dict[str, Any]:
    human_blocks = [
        {
            "type": "text",
            "text": f"MASTER PROFILE:\n{state['master_profile']}",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"JOB DESCRIPTION:\n{state['job_description']}",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"DRAFT RESUME TO AUDIT:\n{state['draft_resume']}",
        },
    ]

    review: ReviewerOutput = await reviewer_llm.ainvoke(
        [
            SystemMessage(content=REVIEWER_SYSTEM),
            HumanMessage(content=human_blocks),
        ]
    )

    best_score = state.get("best_score", 0)
    best_resume = state.get("best_resume", "")
    if review.score >= best_score or not best_resume:
        best_score = review.score
        best_resume = state["draft_resume"]

    return {
        "score": review.score,
        "critique": review.critique,
        "best_score": best_score,
        "best_resume": best_resume,
    }


def should_continue(state: ResumeState) -> str:
    score = state.get("score") or 0
    revisions = state.get("revisions", 0)
    if score >= PASS_SCORE_THRESHOLD or revisions >= MAX_REVISIONS:
        return END
    return "writer"


workflow = StateGraph(ResumeState)
workflow.add_node("gatekeeper", gatekeeper_node)
workflow.add_node("writer", writer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.add_edge(START, "gatekeeper")
workflow.add_conditional_edges("gatekeeper", route_after_gatekeeper, {"writer": "writer", END: END})
workflow.add_edge("writer", "reviewer")
workflow.add_conditional_edges("reviewer", should_continue, {"writer": "writer", END: END})

resume_graph = workflow.compile()


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------
@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health_check():
    return {"status": "ok"}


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
            "master_profile": resp.data[0].get("master_profile", ""),
            "updated_at": resp.data[0].get("updated_at"),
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
    profile = (
        (await master_profile_file.read()).decode("utf-8", errors="replace")
        if master_profile_file and master_profile_file.filename
        else (master_profile_text or "")
    )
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
        raise HTTPException(status_code=400, detail="Master Profile is required.")
    if not jd.strip():
        raise HTTPException(status_code=400, detail="Job Description is required.")

    cache_key = make_cache_key(profile, jd)
    cached = get_cached_result(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    initial_state: ResumeState = {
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
    }

    final_state = await resume_graph.ainvoke(initial_state)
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


@app.post("/tailor-resume-stream")
async def tailor_resume_stream(
    master_profile_file: Optional[UploadFile] = File(None),
    master_profile_text: Optional[str] = Form(None),
    job_description_file: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None),
    auth=Depends(get_authenticated_user),
):
    user_id, db = auth
    profile = (
        (await master_profile_file.read()).decode("utf-8", errors="replace")
        if master_profile_file and master_profile_file.filename
        else (master_profile_text or "")
    )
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

    def sse_event(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    async def event_generator():
        try:
            cache_key = make_cache_key(profile, jd)
            cached = get_cached_result(cache_key)
            if cached is not None:
                yield sse_event({"type": "done", "data": {**cached, "cached": True}})
                return

            yield sse_event({"type": "status", "message": "Gatekeeper agent evaluating role fit..."})

            initial_state: ResumeState = {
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
            }

            final_state = dict(initial_state)
            writer_pass = 0

            async for event in resume_graph.astream_events(initial_state, version="v2"):
                kind = event["event"]
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                if kind == "on_chain_start" and event.get("name") == "writer":
                    writer_pass += 1
                    label = (
                        "Writer agent drafting initial tailored resume..."
                        if writer_pass == 1
                        else f"Writer agent applying Reviewer feedback (Revision {writer_pass - 1} of {MAX_REVISIONS})..."
                    )
                    yield sse_event({"type": "status", "message": label, "reset_draft": True})

                elif kind == "on_chain_start" and event.get("name") == "reviewer":
                    yield sse_event({"type": "status", "message": "Reviewer agent auditing factual grounding & ATS score..."})

                elif kind == "on_chat_model_stream" and node_name == "writer":
                    chunk = event["data"]["chunk"]
                    token_text = extract_text(chunk.content)
                    if token_text:
                        yield sse_event({"type": "token", "text": token_text})

                elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                    output = event["data"].get("output")
                    if isinstance(output, dict):
                        final_state.update(output)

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

            yield sse_event({"type": "done", "data": {**result_payload, "cached": False}})

        except Exception as e:
            yield sse_event({"type": "error", "message": f"{type(e).__name__}: {str(e)}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/download-pdf")
async def download_pdf(payload: PdfRequest, auth=Depends(get_authenticated_user)):
    if not payload.resume_markdown.strip():
        raise HTTPException(status_code=400, detail="Resume markdown is empty.")
    pdf_bytes = markdown_to_pdf_bytes(payload.resume_markdown)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", payload.filename or "Tailored_Resume.pdf")
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )