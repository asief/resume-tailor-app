    import hashlib
    import io
    import json
    import os
    import re
    import asyncio


    from typing import Any, Optional, TypedDict
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from mcp.server.fastmcp import FastMCP
    from dotenv import load_dotenv
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from contextlib import asynccontextmanager
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage, SystemMessage
    from langgraph.graph import END, START, StateGraph
    from pydantic import BaseModel, Field, field_validator
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer
    from supabase import Client, ClientOptions, create_client

    load_dotenv()

    SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
    SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

    FIT_SCORE_THRESHOLD = 40
    PASS_SCORE_THRESHOLD = 90
    MAX_REVISIONS = 1  # 1 initial draft + up to 1 revision = max 2 total Writer passes

    mcp = FastMCP("RoleFit AI", stateless_http=True)
    mcp.settings.streamable_http_path = "/"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(title="RoleFit AI — Multi-Agent Resume Engine", lifespan=lifespan)


    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^chrome-extension://.*$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    os.makedirs("static", exist_ok=True)
    app.mount("/static", StaticFiles(directory="static"), name="static")

    RESULT_CACHE: dict[str, dict[str, Any]] = {}


    # ---------------------------------------------------------------------------
    # Pydantic Schemas
    # ---------------------------------------------------------------------------
    class ProfileUpdate(BaseModel):
        master_profile: str


    class PdfRequest(BaseModel):
        resume_markdown: str
        filename: str = "RoleFit_AI_Resume.pdf"


    class GatekeeperOutput(BaseModel):
        is_fit: bool = Field(description="True if candidate meets core domain/seniority or transferable requirements, False otherwise.")
        fit_score: int = Field(description="Baseline role fit score from 0 to 100.")
        fit_reason: str = Field(description="Concise explanation of fit or critical missing requirements.")
        matched_skills: list[str] = Field(
            default_factory=list,
            description="Up to 10 high-priority JD skills/capabilities supported directly or via clear transferable experience in the Master Profile.",
        )
        missing_skills: list[str] = Field(
            default_factory=list,
            description="Up to 10 important JD keywords/tools not explicitly found in the Master Profile.",
        )
        hard_gaps: list[str] = Field(
            default_factory=list,
            description="Only mandatory deal-breakers that cannot be bridged by transferable experience.",
        )

        @field_validator("matched_skills", "missing_skills", "hard_gaps", mode="before")
        @classmethod
        def coerce_to_string_list(cls, v: Any) -> list[str]:
            if isinstance(v, list):
                return [str(item).strip() for item in v if str(item).strip()][:10]
            if isinstance(v, str):
                # Clean accidental XML tags or bullet/comma formatting from lightweight models
                cleaned = re.sub(r"<[^>]+>", "\n", v)
                items = [
                    line.strip(" -*•\t\r")
                    for line in re.split(r"[\n,;]+", cleaned)
                    if line.strip(" -*•\t\r")
                ]
                return items[:10]
            return []

    class BulkJobItem(BaseModel):
        title: str
        company: str = ""
        location: str = ""
        url: str = ""
        snippet: str = ""


    class BulkPreflightRequest(BaseModel):
        jobs: list[BulkJobItem]


    class BulkScoreOutput(BaseModel):
        is_fit: bool = Field(description="True if candidate has realistic direct or transferable fit, False otherwise.")
        fit_score: int = Field(description="Role fit score from 0 to 100.")
        reason: str = Field(description="One crisp sentence (max 18 words) explaining why it fits or does not fit.")



    class ReviewerOutput(BaseModel):
        keyword_alignment_score: int = Field(
            description="0-40: Coverage of high-priority JD skills/keywords present in Master Profile."
        )
        grounding_compliance_score: int = Field(
            description="0-35: Strict factual accuracy and adherence to Master Profile rules (0 if any hallucination)."
        )
        template_ats_score: int = Field(
            description="0-25: Exact Markdown structure, MM/YYYY dates (including education), middle-dot headline, and clean ATS formatting."
        )
        score: int = Field(description="Exact sum of the three sub-scores (0 to 100).")
        missing_keywords: list[str] = Field(
            default_factory=list,
            description="Exact high-priority JD keywords present in Master Profile but missing from the draft.",
        )
        violations: list[str] = Field(
            default_factory=list,
            description="Any hallucinated facts, broken Master Profile constraints, or template formatting errors.",
        )
        critique: str = Field(
            default="Improve alignment with high-priority job description keywords and ensure strict template compliance.",
            description="Targeted, line-by-line edit instructions to fix missing_keywords and violations.",
        )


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
        best_audit: dict[str, Any]


    # ---------------------------------------------------------------------------
    # Helpers: Caching, History Persistence, Extraction & PDF
    # ---------------------------------------------------------------------------
    def normalize_for_cache(text: str) -> str:
        """Strips extension headers, LinkedIn UI boilerplate, and punctuation so identical JDs match across extension and web."""
        t = re.sub(r"^Source URL:\s*https?://\S+\s*", "", text.strip(), flags=re.MULTILINE)
        t = re.sub(r"^\(\d+\)\s*", "", t)
        t = re.sub(r"\s*\|\s*LinkedIn.*$", "", t, flags=re.MULTILINE | re.IGNORECASE)
        t = re.sub(r"\b(about the job|show more|show less)\b", " ", t, flags=re.IGNORECASE)
        words = re.findall(r"[a-z0-9]+", t.lower())
        return " ".join(words)


    def make_cache_key(user_id: str, profile: str, jd: str) -> str:
        norm_profile = normalize_for_cache(profile)
        norm_jd = normalize_for_cache(jd)
        raw = f"{user_id}|||{norm_profile}|||{norm_jd}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


    def get_cached_result(user_id: str, db: Client, cache_key: str, jd: str = "") -> Optional[dict[str, Any]]:
        # 1. Fast L1 in-memory cache
        if cache_key in RESULT_CACHE:
            return RESULT_CACHE[cache_key]

        # 2. Persistent L2 Supabase cache
        try:
            resp = (
                db.table("resume_cache")
                .select("result_payload")
                .eq("user_id", user_id)
                .eq("cache_key", cache_key)
                .execute()
            )
            if resp.data and len(resp.data) > 0:
                payload = resp.data[0].get("result_payload")
                if isinstance(payload, dict) and payload.get("tailored_resume"):
                    RESULT_CACHE[cache_key] = payload
                    return payload
        except Exception as e:
            print(f"[get_cached_result ERROR] {type(e).__name__}: {e}")

        # 3. Fallback check against saved resume_history by normalized JD content
        if jd:
            target_norm_jd = normalize_for_cache(jd)
            if target_norm_jd:
                try:
                    hist_resp = (
                        db.table("resume_history")
                        .select("job_description, tailored_resume, fit_score, opus_score, audit")
                        .eq("user_id", user_id)
                        .order("created_at", desc=True)
                        .limit(50)
                        .execute()
                    )
                    for row in hist_resp.data or []:
                        if normalize_for_cache(row.get("job_description") or "") == target_norm_jd:
                            reconstructed = {
                                "is_fit": True,
                                "fit_score": int(row.get("fit_score") or 0),
                                "fit_reason": "Matched previously approved resume from history.",
                                "tailored_resume": row.get("tailored_resume") or "",
                                "score": int(row.get("opus_score") or 0),
                                "revisions": 0,
                                "critique": "",
                                "audit": row.get("audit") or {},
                            }
                            if reconstructed["tailored_resume"]:
                                set_cached_result(user_id, db, cache_key, reconstructed)
                                return reconstructed
                except Exception as e:
                    print(f"[history_cache_fallback ERROR] {type(e).__name__}: {e}")

        return None


    def set_cached_result(user_id: str, db: Client, cache_key: str, payload: dict[str, Any]) -> None:
        if len(RESULT_CACHE) > 200:
            oldest_key = next(iter(RESULT_CACHE))
            RESULT_CACHE.pop(oldest_key, None)
        RESULT_CACHE[cache_key] = payload

        try:
            db.table("resume_cache").upsert(
                {
                    "user_id": user_id,
                    "cache_key": cache_key,
                    "result_payload": payload,
                }
            ).execute()
        except Exception as e:
            print(f"[set_cached_result ERROR] {type(e).__name__}: {e}")


    def extract_jd_metadata(jd: str, tailored_resume: str) -> tuple[str, str]:
        """Extracts a clean role title and optional Source URL from captured JD or tailored resume."""
        source_url = ""
        url_match = re.search(r"^Source URL:\s*(https?://\S+)", jd, re.MULTILINE)
        if url_match:
            source_url = url_match.group(1).strip()

        first_line = ""
        for line in jd.splitlines():
            cleaned = line.strip()
            if cleaned and not cleaned.startswith("Source URL:"):
                first_line = cleaned
                break

        first_line = re.sub(r"^\(\d+\)\s*", "", first_line)
        first_line = re.sub(r"\s*\|\s*LinkedIn.*$", "", first_line, flags=re.IGNORECASE).strip()

        if not first_line or len(first_line) > 120:
            headline_match = re.search(r"^\*\*(.+?)\*\*", tailored_resume, re.MULTILINE)
            if headline_match:
                first_line = re.split(r"[·|]", headline_match.group(1))[0].strip()

        job_title = (first_line or "Tailored Resume")[:120]
        return job_title, source_url


    def save_to_history(user_id: str, db: Client, jd: str, payload: dict[str, Any]) -> None:
        """Persists generated fit resumes (including cached hits) so the web dashboard shows them."""
        if not payload.get("is_fit") or not payload.get("tailored_resume"):
            return
        try:
            target_norm_jd = normalize_for_cache(jd)
            recent = (
                db.table("resume_history")
                .select("id, job_description")
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .limit(20)
                .execute()
            )
            for row in recent.data or []:
                if normalize_for_cache(row.get("job_description") or "") == target_norm_jd:
                    return

            job_title, source_url = extract_jd_metadata(jd, payload["tailored_resume"])
            db.table("resume_history").insert(
                {
                    "user_id": user_id,
                    "job_title": job_title,
                    "source_url": source_url,
                    "job_description": jd,
                    "tailored_resume": payload["tailored_resume"],
                    "fit_score": int(payload.get("fit_score") or 0),
                    "opus_score": int(payload.get("score") or 0),
                    "audit": payload.get("audit") or {},
                }
            ).execute()
        except Exception as e:
            print(f"[save_to_history ERROR] {type(e).__name__}: {e}")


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


    async def extract_upload_text(upload: Optional[UploadFile]) -> str:
        if not upload or not upload.filename:
            return ""

        raw_bytes = await upload.read()
        if not raw_bytes:
            return ""

        filename_lower = upload.filename.lower()

        if filename_lower.endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            except ImportError:
                raise HTTPException(
                    status_code=400,
                    detail="PDF upload requires 'pypdf' installed on the server, or paste plain text/Markdown.",
                )
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to read PDF file: {str(e)}")

        if filename_lower.endswith(".docx"):
            try:
                import docx

                doc = docx.Document(io.BytesIO(raw_bytes))
                return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
            except ImportError:
                raise HTTPException(
                    status_code=400,
                    detail="DOCX upload requires 'python-docx' installed on the server, or paste plain text/Markdown.",
                )
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to read DOCX file: {str(e)}")

        return raw_bytes.decode("utf-8", errors="replace").strip()


    def markdown_to_pdf_bytes(md_text: str) -> bytes:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            leftMargin=0.6 * inch,
            rightMargin=0.6 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch,
        )

        styles = getSampleStyleSheet()
        name_style = ParagraphStyle(
            "TemplateName",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15.5,
            leading=19,
            spaceAfter=2,
            textColor="#0f172a",
        )
        headline_style = ParagraphStyle(
            "TemplateHeadline",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13.5,
            spaceAfter=2,
            textColor="#1e293b",
        )
        contact_style = ParagraphStyle(
            "TemplateContact",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            spaceAfter=6,
            textColor="#475569",
        )
        h2_style = ParagraphStyle(
            "TemplateSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            spaceBefore=9,
            spaceAfter=2,
            textColor="#0f172a",
        )
        h3_style = ParagraphStyle(
            "TemplateRole",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13.5,
            spaceBefore=6,
            spaceAfter=1.5,
            textColor="#0f172a",
        )
        engagement_style = ParagraphStyle(
            "TemplateEngagement",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9.2,
            leading=12.5,
            spaceAfter=3,
            textColor="#334155",
        )
        body_style = ParagraphStyle(
            "TemplateBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.2,
            spaceAfter=3.5,
            textColor="#1e293b",
        )
        bullet_style = ParagraphStyle(
            "TemplateBullet",
            parent=body_style,
            leftIndent=13,
            firstLineIndent=-8,
            spaceAfter=2.5,
        )

        def format_inline(text: str) -> str:
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
            text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
            text = re.sub(r"<u>(.+?)</u>", r"<u>\1</u>", text)
            return text

        story = []
        lines = md_text.splitlines()
        header_line_count = 0
        in_header = False

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 2.5))
                continue

            if line.startswith("# "):
                in_header = True
                header_line_count = 0
                story.append(Paragraph(format_inline(line[2:].strip().upper()), name_style))
            elif line.startswith("## "):
                in_header = False
                story.append(Paragraph(format_inline(line[3:].strip()), h2_style))
                story.append(HRFlowable(width="100%", thickness=0.75, color="#94a3b8", spaceBefore=0, spaceAfter=4))
            elif line.startswith("### "):
                in_header = False
                story.append(Paragraph(format_inline(line[4:].strip()), h3_style))
            elif line.startswith("- ") or line.startswith("* "):
                in_header = False
                bullet_text = format_inline(line[2:].strip())
                story.append(Paragraph(f"•  {bullet_text}", bullet_style))
            else:
                if in_header and header_line_count == 0:
                    header_line_count += 1
                    clean_headline = line.strip("*")
                    story.append(Paragraph(format_inline(clean_headline), headline_style))
                elif in_header and header_line_count == 1:
                    header_line_count += 1
                    story.append(Paragraph(format_inline(line), contact_style))
                elif (
                    line.startswith("Engagements:")
                    or line.startswith("Client:")
                    or line.startswith("*Engagements:")
                    or line.startswith("*Client:")
                ):
                    story.append(Paragraph(format_inline(line.strip("*")), engagement_style))
                else:
                    story.append(Paragraph(format_inline(line), body_style))

        if not story:
            story.append(Paragraph("Empty resume content.", body_style))

        doc.build(story)
        return buffer.getvalue()


    # ---------------------------------------------------------------------------
    # Supabase JWT Verification & Shared Input Resolution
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


    async def resolve_inputs(
        user_id: str,
        db: Client,
        master_profile_file: Optional[UploadFile],
        master_profile_text: Optional[str],
        job_description_file: Optional[UploadFile],
        job_description_text: Optional[str],
    ) -> tuple[str, str]:
        profile = await extract_upload_text(master_profile_file) or (master_profile_text or "").strip()
        if not profile:
            resp = db.table("user_profiles").select("master_profile").eq("user_id", user_id).execute()
            if resp.data and len(resp.data) > 0:
                profile = (resp.data[0].get("master_profile") or "").strip()

        jd = await extract_upload_text(job_description_file) or (job_description_text or "").strip()

        if not profile:
            raise HTTPException(
                status_code=400,
                detail="No Master Profile found. Please paste or upload your Master Experience and click 'Save Master Profile'.",
            )
        if not jd:
            raise HTTPException(status_code=400, detail="Job Description is required.")

        return profile, jd


    # ---------------------------------------------------------------------------
    # LangGraph 3-Agent Pipeline (Haiku Gatekeeper -> Sonnet Writer <-> Opus Reviewer)
    # ---------------------------------------------------------------------------
    gatekeeper_llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=1024,
    ).with_structured_output(GatekeeperOutput)

    bulk_scorer_llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0,
        max_tokens=256,
    ).with_structured_output(BulkScoreOutput)

    BULK_SCORER_SYSTEM = (
        "You are a sharp, pragmatic senior recruiter triaging SHORT job search cards against a candidate's Master Profile.\n\n"
        "CORE RULES:\n"
        "1. HONOR PROFILE CONSTRAINTS FIRST: If the Master Profile specifies target roles, career boundaries, "
        "or explicitly excluded roles/tracks, strictly enforce them.\n"
        "2. MATCH THE ROLE TRACK, NOT JUST KEYWORDS: Never score a job highly merely because it shares a platform, "
        "product, or word (e.g., 'Lead', 'Senior', 'Architect') with the profile. Compare the job's actual day-to-day "
        "track (functional/business/advisory/management vs. hands-on coding/engineering/implementation) against the "
        "candidate's demonstrated track in the Master Profile.\n"
        "3. BENEFIT OF THE DOUBT ON SHORT SNIPPETS: Because search cards are brief, do not penalize a role inside the "
        "candidate's track just because the snippet is incomplete or mentions 2–3 secondary learnable tools not listed.\n\n"
        "SCORING RUBRIC:\n"
        "- 70 to 95 (Strong / Green): Directly matches the candidate's target roles, core track, and seniority level, "
        "even with minor secondary tool or domain differences.\n"
        "- 45 to 69 (Convertible / Amber): Adjacent roles within the same general track where gaps can plausibly be "
        "bridged in screening or interviews.\n"
        "- 0 to 39 (Skip / Red): Explicitly excluded roles in the Master Profile, or clear track/profession mismatches "
        "(e.g., hands-on coding/engineering roles for a non-coding functional/business candidate, or vice versa, or "
        "unrelated professions and mandatory licenses the candidate lacks).\n\n"
        f"Set is_fit=True whenever fit_score >= {FIT_SCORE_THRESHOLD}. Keep `reason` to one crisp sentence under 18 words."
    )




    writer_llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.2,
        max_tokens=3200,
        streaming=False,
    )

    reviewer_llm = ChatAnthropic(
        model="claude-opus-4-6",
        temperature=0,
        max_tokens=1500,
    ).with_structured_output(ReviewerOutput)


    GATEKEEPER_SYSTEM = (
        "You are a pragmatic, objective senior technical recruiter and ATS gatekeeper. "
        "Evaluate the target Job Description against the candidate's Master Profile to determine whether "
        "the role is a realistic, high-ROI application target.\n\n"
        "CORE EVALUATION RULES:\n"
        "1. HONOR PROFILE CONSTRAINTS FIRST: If the Master Profile specifies target roles, career boundaries, "
        "seniority scope, or explicitly excluded roles/tracks, strictly enforce them.\n"
        "2. MATCH THE ROLE TRACK, NOT JUST KEYWORDS: Never score a job highly merely because it shares a platform, "
        "product, certification, or title word (e.g., 'Lead', 'Senior', 'Architect') with the Master Profile. "
        "Verify that the job's actual day-to-day track (functional/business/advisory/management vs. hands-on "
        "coding/engineering/implementation) genuinely matches the candidate's demonstrated track.\n"
        "3. TRANSFERABLE FIT VS. HARD GAPS: Distinguish between learnable secondary tools/domain keywords "
        "(minor gaps) and true deal-breakers such as explicitly excluded roles, wrong career tracks, "
        "or mandatory credentials/deep specialist experience the candidate clearly lacks.\n\n"
        "SCORING RUBRIC (0 to 100):\n"
        "- 70 to 100 (Strong Fit): Directly aligns with the candidate's target roles, core track, and seniority level, "
        "even if a few secondary tools or domain terms differ.\n"
        "- 40 to 69 (Convertible / Adjacent Fit): Within the same general track with partial overlap where minor gaps "
        "can realistically be bridged during screening or interviews.\n"
        "- 0 to 39 (Skip / Low Fit): Explicitly excluded roles in the Master Profile, clear day-to-day track mismatches "
        "(e.g., hands-on coding/engineering roles for a non-coding functional/business candidate, or vice versa), "
        "or unrelated professions and mandatory licenses the candidate lacks.\n\n"
        f"Set `is_fit` to True if and only if `fit_score >= {FIT_SCORE_THRESHOLD}` and no explicit Master Profile exclusion applies. "
        "Return a concise `fit_reason`, plus accurate `matched_skills`, `missing_skills`, and `hard_gaps` grounded strictly in the Master Profile."
    )


    WRITER_SYSTEM = """You are an executive resume writer and ATS optimization specialist.
    Generate a tailored resume in clean Markdown that strictly follows the EXACT template structure and section order below:

    # FULL NAME IN ALL CAPS
    **Target Role Title · Key Domain Pillar 1 · Key Domain Pillar 2 · Key Domain Pillar 3**
    City, Country | Phone | Email

    ## Summary
    One concise, high-impact paragraph (4–6 sentences) tailored directly to the target Job Description.

    ## Core Competencies
    Skill 1 | Skill 2 | Skill 3 | Skill 4 | Skill 5 | Skill 6 | Skill 7 | Skill 8 | Skill 9 | Skill 10

    **Tools:** Comma-separated list of relevant tools, platforms, and frameworks from the Master Profile.

    ## Experience

    ### Role Title | Organisation Name | MM/YYYY - Present
    Engagements: Brief context line (client, sector, location, dates) if applicable.
    - Action-oriented bullet point grounded strictly in the Master Profile.
    - Action-oriented bullet point with confirmed metrics where applicable.

    ### Previous Role Title | Previous Organisation | MM/YYYY - MM/YYYY
    Client: Brief client/sector line if applicable.
    - Action-oriented bullet point.

    ## Independent AI Projects (INCLUDE ONLY if the JD mentions AI, GenAI, LLMs, automation, or technical product/architecture builds)
    ### RoleFit AI — Multi-Agent Resume & Job-Matching Platform | Independent Build | 2026
    - 2–3 concise bullets strictly from Section 7 of the Master Profile (never attributed to Cognizant or HMRC).

    ## Certifications
    - Certification Name, Issuing Body
    - Certification Name

    ## Education
    - Degree Name, Institution Name | MM/YYYY - MM/YYYY

    STRICT RULES:
    1. NEVER invent employers, job titles, dates, metrics, or certifications not present in the Master Profile.
    2. Respect every explicit constraint written inside the Master Profile (such as forbidden titles, framing rules, or metric wording).
    3. Use the exact section headings (`## Summary`, `## Core Competencies`, `## Experience`, optional `## Independent AI Projects` when relevant to the JD, `## Certifications`, `## Education`), middle dots (`·`) in the headline under the name, one `###` heading per employer, and `MM/YYYY - MM/YYYY` (or `MM/YYYY - Present`) date format across both Experience and Education.
    4. Output clean Markdown ONLY—do NOT wrap output in ```markdown fences or add conversational commentary.
    5. TRANSFERABLE POSITIONING FOR NON-PEGA / BROADER ROLES: If the Job Description does NOT ask for Pega (e.g., general Lead BA, Technical Product Owner, Presales/Solution Consultant, or AI Solutions), de-emphasize Pega jargon in the headline, Summary, and top bullets. Frame that real experience in universal, platform-agnostic business and architectural terms (e.g., "enterprise case management & workflow modernisation", "automated decisioning", "API & UX modernisation", "RFP solutioning & CXO demos", "production multi-agent AI architecture") while remaining 100% factually faithful to the Master Profile."""

    REVIEWER_SYSTEM = (
        "You are a strict ATS, template-compliance, and factual-grounding auditor. "
        "Compare the Draft Resume against both the Master Profile and the Job Description using a 100-point rubric:\n"
        "1. keyword_alignment_score (0-40): Coverage of high-priority JD skills/keywords supported directly or transferably by the Master Profile.\n"
        "2. grounding_compliance_score (0-35): Every fact, title, date, metric, and skill is strictly supported by the Master Profile "
        "and obeys every explicit constraint in the Master Profile (score 0 if any hallucination or rule violation exists).\n"
        "3. template_ats_score (0-25): Strict adherence to the required Markdown template (# NAME, bold headline using middle dots `·`, contact line, "
        "## Summary, ## Core Competencies with pipe-separated skills and **Tools:** line, ## Experience with one ### Role | Company | MM/YYYY - MM/YYYY per employer, "
        "optional ## Independent AI Projects when the JD values AI/technical builds, ## Certifications, ## Education with MM/YYYY - MM/YYYY dates).\n"
        "Set `score` to the exact sum of the three sub-scores. List exact `missing_keywords` and `violations`, and provide concise, "
        "targeted edit instructions in `critique`."
    )



    def _static_context_block(profile: str, jd: str) -> dict[str, Any]:
        return {
            "type": "text",
            "text": f"MASTER PROFILE:\n{profile}\n\nJOB DESCRIPTION:\n{jd}",
            "cache_control": {"type": "ephemeral"},
        }


    async def gatekeeper_node(state: ResumeState) -> dict[str, Any]:
        prompt = f"MASTER PROFILE:\n{state['master_profile']}\n\nJOB DESCRIPTION:\n{state['job_description']}"
        result: GatekeeperOutput = await gatekeeper_llm.ainvoke(
            [
                SystemMessage(content=GATEKEEPER_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )
        return {
            "is_fit": result.is_fit and result.fit_score >= FIT_SCORE_THRESHOLD,
            "fit_score": result.fit_score,
            "fit_reason": result.fit_reason,
        }


    def route_after_gatekeeper(state: ResumeState) -> str:
        return "writer" if state.get("is_fit") else END


    async def writer_node(state: ResumeState) -> dict[str, Any]:
        revisions = state.get("revisions", 0)
        critique = state.get("critique", "")

        instruction = (
            "Generate the initial tailored resume in the exact required Markdown template format."
            if not critique
            else (
                f"Revise the previous draft resume to resolve every point in this Reviewer critique "
                f"while preserving the exact template structure:\n{critique}\n\n"
                f"PREVIOUS DRAFT:\n{state['draft_resume']}"
            )
        )

        human_blocks = [
            _static_context_block(state["master_profile"], state["job_description"]),
            {"type": "text", "text": instruction},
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
            _static_context_block(state["master_profile"], state["job_description"]),
            {"type": "text", "text": f"DRAFT RESUME TO AUDIT:\n{state['draft_resume']}"},
        ]

        review: ReviewerOutput = await reviewer_llm.ainvoke(
            [
                SystemMessage(content=REVIEWER_SYSTEM),
                HumanMessage(content=human_blocks),
            ]
        )

        computed_score = (
            review.keyword_alignment_score
            + review.grounding_compliance_score
            + review.template_ats_score
        )
        final_score = computed_score if 0 <= computed_score <= 100 else review.score

        critique_parts = []
        if review.violations:
            critique_parts.append("VIOLATIONS TO FIX:\n- " + "\n- ".join(review.violations))
        if review.missing_keywords:
            critique_parts.append("MISSING JD KEYWORDS TO INTEGRATE (IF SUPPORTED):\n- " + "\n- ".join(review.missing_keywords))
        if review.critique and review.critique.strip():
            critique_parts.append(f"ACTIONABLE INSTRUCTIONS:\n{review.critique.strip()}")

        critique_text = "\n\n".join(critique_parts).strip()
        if not critique_text and final_score < PASS_SCORE_THRESHOLD:
            critique_text = (
                "Strengthen alignment with key requirements and terminology from the Job Description "
                "while strictly preserving all facts and template rules from the Master Profile."
            )

        current_audit = {
            "keyword_alignment_score": review.keyword_alignment_score,
            "grounding_compliance_score": review.grounding_compliance_score,
            "template_ats_score": review.template_ats_score,
            "missing_keywords": review.missing_keywords,
            "violations": review.violations,
            "critique": (review.critique or "").strip(),
        }

        best_score = state.get("best_score", 0)
        best_resume = state.get("best_resume", "")
        best_audit = state.get("best_audit") or current_audit

        if final_score >= best_score or not best_resume:
            best_score = final_score
            best_resume = state["draft_resume"]
            best_audit = current_audit

        return {
            "score": final_score,
            "critique": critique_text,
            "best_score": best_score,
            "best_resume": best_resume,
            "best_audit": best_audit,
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


    def build_result_payload(final_state: dict[str, Any]) -> dict[str, Any]:
        return {
            "is_fit": final_state["is_fit"],
            "fit_score": final_state["fit_score"],
            "fit_reason": final_state["fit_reason"],
            "tailored_resume": final_state["best_resume"] or final_state["draft_resume"],
            "score": final_state["best_score"] or final_state["score"],
            "revisions": final_state["revisions"],
            "critique": final_state["critique"],
            "audit": final_state.get("best_audit") or {},
        }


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


    @app.get("/me/history")
    async def get_my_history(auth=Depends(get_authenticated_user)):
        user_id, db = auth
        try:
            resp = (
                db.table("resume_history")
                .select("id, job_title, source_url, job_description, tailored_resume, fit_score, opus_score, audit, created_at")
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .limit(30)
                .execute()
            )
            return {"items": resp.data or []}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"History query failed: {str(e)}")


    @app.delete("/me/history/{item_id}")
    async def delete_history_item(item_id: str, auth=Depends(get_authenticated_user)):
        user_id, db = auth
        try:
            db.table("resume_history").delete().eq("id", item_id).eq("user_id", user_id).execute()
            return {"status": "deleted"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Delete history failed: {str(e)}")


    @app.post("/preflight-check")

    @app.post("/bulk-preflight")
    async def bulk_preflight(
        payload: BulkPreflightRequest,
        auth=Depends(get_authenticated_user),
    ):
        """Scores up to 15 scraped job cards in parallel using Haiku + Master Profile prompt caching."""
        user_id, db = auth
        resp = db.table("user_profiles").select("master_profile").eq("user_id", user_id).execute()
        profile = ""
        if resp.data and len(resp.data) > 0:
            profile = (resp.data[0].get("master_profile") or "").strip()

        if not profile:
            raise HTTPException(
                status_code=400,
                detail="No saved Master Profile found. Save your Master Profile on the web dashboard first.",
            )

        jobs_to_score = payload.jobs[:15]
        if not jobs_to_score:
            return {"results": []}

        semaphore = asyncio.Semaphore(5)
        cached_profile_block = {
            "type": "text",
            "text": f"MASTER PROFILE:\n{profile}",
            "cache_control": {"type": "ephemeral"},
        }

        async def score_one(job: BulkJobItem) -> dict[str, Any]:
            job_text = (
                f"JOB CARD:\n"
                f"Title: {job.title}\n"
                f"Company: {job.company}\n"
                f"Location: {job.location}\n"
                f"Details/Skills: {job.snippet[:1200]}"
            )
            async with semaphore:
                try:
                    res: BulkScoreOutput = await bulk_scorer_llm.ainvoke(
                        [
                            SystemMessage(content=BULK_SCORER_SYSTEM),
                            HumanMessage(content=[cached_profile_block, {"type": "text", "text": job_text}]),
                        ]
                    )
                    return {
                        "title": job.title,
                        "company": job.company,
                        "location": job.location,
                        "url": job.url,
                        "is_fit": res.is_fit and res.fit_score >= FIT_SCORE_THRESHOLD,
                        "fit_score": res.fit_score,
                        "reason": res.reason,
                    }
                except Exception as e:
                    return {
                        "title": job.title,
                        "company": job.company,
                        "location": job.location,
                        "url": job.url,
                        "is_fit": False,
                        "fit_score": 0,
                        "reason": f"Could not score: {type(e).__name__}",
                    }

        results = await asyncio.gather(*(score_one(j) for j in jobs_to_score))
        results.sort(key=lambda x: x["fit_score"], reverse=True)
        return {"results": results}

    async def preflight_check(
        master_profile_file: Optional[UploadFile] = File(None),
        master_profile_text: Optional[str] = Form(None),
        job_description_file: Optional[UploadFile] = File(None),
        job_description_text: Optional[str] = Form(None),
        auth=Depends(get_authenticated_user),
    ):
        """Fast Haiku-only keyword gap check before spending Sonnet/Opus tokens."""
        user_id, db = auth
        profile, jd = await resolve_inputs(
            user_id,
            db,
            master_profile_file,
            master_profile_text,
            job_description_file,
            job_description_text,
        )

        try:
            prompt = f"MASTER PROFILE:\n{profile}\n\nJOB DESCRIPTION:\n{jd}"
            result: GatekeeperOutput = await gatekeeper_llm.ainvoke(
                [
                    SystemMessage(content=GATEKEEPER_SYSTEM),
                    HumanMessage(content=prompt),
                ]
            )
            return {
                "is_fit": result.is_fit and result.fit_score >= FIT_SCORE_THRESHOLD,
                "fit_score": result.fit_score,
                "fit_reason": result.fit_reason,
                "matched_skills": result.matched_skills,
                "missing_skills": result.missing_skills,
                "hard_gaps": result.hard_gaps,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Pre-flight check failed: {str(e)}")


    @app.post("/tailor-resume")
    async def tailor_resume(
        master_profile_file: Optional[UploadFile] = File(None),
        master_profile_text: Optional[str] = Form(None),
        job_description_file: Optional[UploadFile] = File(None),
        job_description_text: Optional[str] = Form(None),
        auth=Depends(get_authenticated_user),
    ):
        user_id, db = auth
        profile, jd = await resolve_inputs(
            user_id,
            db,
            master_profile_file,
            master_profile_text,
            job_description_file,
            job_description_text,
        )

        cache_key = make_cache_key(user_id, profile, jd)
        cached = get_cached_result(user_id, db, cache_key, jd)
        if cached is not None:
            save_to_history(user_id, db, jd, cached)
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
            "best_audit": {},
        }

        final_state = await resume_graph.ainvoke(initial_state)
        result_payload = build_result_payload(final_state)
        set_cached_result(user_id, db, cache_key, result_payload)
        save_to_history(user_id, db, jd, result_payload)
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
        profile, jd = await resolve_inputs(
            user_id,
            db,
            master_profile_file,
            master_profile_text,
            job_description_file,
            job_description_text,
        )

        def sse_event(payload: dict) -> str:
            return f"data: {json.dumps(payload)}\n\n"

        async def event_generator():
            try:
                cache_key = make_cache_key(user_id, profile, jd)
                cached = get_cached_result(user_id, db, cache_key, jd)
                if cached is not None:
                    save_to_history(user_id, db, jd, cached)
                    yield sse_event({"type": "done", "data": {**cached, "cached": True}})
                    return

                yield sse_event({"type": "status", "message": "Step 1/3: Gatekeeper agent evaluating role fit..."})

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
                    "best_audit": {},
                }

                final_state = dict(initial_state)
                writer_pass = 0

                async for event in resume_graph.astream_events(initial_state, version="v2"):
                    kind = event["event"]
                    name = event.get("name", "")

                    if kind == "on_chain_end" and name == "gatekeeper":
                        out = event["data"].get("output") or {}
                        if out.get("is_fit"):
                            yield sse_event({
                                "type": "status",
                                "message": f"Gatekeeper passed (Fit: {out.get('fit_score')}/100). Handing off to Sonnet Writer...",
                            })

                    elif kind == "on_chain_start" and name == "writer":
                        writer_pass += 1
                        label = (
                            "Step 2/3: Sonnet Writer drafting initial resume (Draft 1)..."
                            if writer_pass == 1
                            else f"Sonnet Writer revising resume based on Opus critique (Revision {writer_pass - 1} of {MAX_REVISIONS})..."
                        )
                        yield sse_event({"type": "status", "message": label})

                    elif kind == "on_chain_start" and name == "reviewer":
                        yield sse_event({
                            "type": "status",
                            "message": f"Step 3/3: Opus Reviewer auditing Draft {writer_pass} for ATS score & grounding...",
                        })

                    elif kind == "on_chain_end" and name == "reviewer":
                        out = event["data"].get("output") or {}
                        rev_score = out.get("score", 0)
                        if rev_score >= PASS_SCORE_THRESHOLD or writer_pass > MAX_REVISIONS:
                            yield sse_event({
                                "type": "status",
                                "message": f"Reviewer approved resume (Score: {rev_score}/100). Finalizing...",
                            })
                        else:
                            yield sse_event({
                                "type": "status",
                                "message": f"Reviewer scored {rev_score}/100 (below {PASS_SCORE_THRESHOLD}). Sending back to Sonnet for revision...",
                            })

                    elif kind == "on_chain_end" and name == "LangGraph":
                        output = event["data"].get("output")
                        if isinstance(output, dict):
                            final_state.update(output)

                result_payload = build_result_payload(final_state)
                set_cached_result(user_id, db, cache_key, result_payload)
                save_to_history(user_id, db, jd, result_payload)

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
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", payload.filename or "RoleFit_AI_Resume.pdf")
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

 ## ---------------------------------------------------------------------------
# Remote MCP Server (Streamable HTTP) for Claude Custom Connector
# ---------------------------------------------------------------------------
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
ROLEFIT_USER_ID = os.getenv("ROLEFIT_USER_ID", "").strip()
MCP_API_KEY = os.getenv("MCP_API_KEY", "").strip()


def _get_service_db() -> Client:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise ValueError("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY env vars.")
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)


def _get_mcp_master_profile(db: Client) -> str:
    if not ROLEFIT_USER_ID:
        raise ValueError("Missing ROLEFIT_USER_ID env var.")
    resp = (
        db.table("user_profiles")
        .select("master_profile")
        .eq("user_id", ROLEFIT_USER_ID)
        .execute()
    )
    if not resp.data:
        raise ValueError("No Master Profile found in Supabase for ROLEFIT_USER_ID.")
    return (resp.data[0].get("master_profile") or "").strip()


@mcp.tool()
async def check_role_fit(job_description: str) -> dict[str, Any]:
    """
    Fast Haiku pre-flight check. Evaluates a Job Description against the saved
    Master Profile and returns fit score, matched skills, missing skills, and
    hard gaps without running the full resume writer.
    """
    db = _get_service_db()
    profile = _get_mcp_master_profile(db)
    prompt = f"MASTER PROFILE:\n{profile}\n\nJOB DESCRIPTION:\n{job_description}"
    result: GatekeeperOutput = await gatekeeper_llm.ainvoke(
        [SystemMessage(content=GATEKEEPER_SYSTEM), HumanMessage(content=prompt)]
    )
    return {
        "is_fit": result.is_fit and result.fit_score >= FIT_SCORE_THRESHOLD,
        "fit_score": result.fit_score,
        "fit_reason": result.fit_reason,
        "matched_skills": result.matched_skills,
        "missing_skills": result.missing_skills,
        "hard_gaps": result.hard_gaps,
    }


@mcp.tool()
async def generate_tailored_resume(job_description: str) -> dict[str, Any]:
    """
    Runs the full RoleFit AI multi-agent pipeline (Haiku Gatekeeper ->
    Sonnet Writer <-> Opus Reviewer) using the saved Master Profile and returns
    a tailored, ATS-ready Markdown resume plus Opus audit scores. Checks cache first
    and saves fit results to history.
    """
    db = _get_service_db()
    profile = _get_mcp_master_profile(db)
    cache_key = make_cache_key(ROLEFIT_USER_ID, profile, job_description)

    cached = get_cached_result(ROLEFIT_USER_ID, db, cache_key, jd=job_description)
    if cached is not None:
        save_to_history(ROLEFIT_USER_ID, db, job_description, cached)
        return {**cached, "cached": True}

    initial_state: ResumeState = {
        "master_profile": profile,
        "job_description": job_description,
        "is_fit": False,
        "fit_score": 0,
        "fit_reason": "",
        "draft_resume": "",
        "critique": "",
        "score": None,
        "revisions": 0,
        "best_resume": "",
        "best_score": 0,
        "best_audit": {},
    }

    final_state = await resume_graph.ainvoke(initial_state)
    result_payload = build_result_payload(final_state)
    set_cached_result(ROLEFIT_USER_ID, db, cache_key, result_payload)
    save_to_history(ROLEFIT_USER_ID, db, job_description, result_payload)
    return {**result_payload, "cached": False}


@app.middleware("http")
async def protect_mcp_endpoint(request: Request, call_next):
    if request.url.path.startswith("/mcp") and MCP_API_KEY:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "").strip() if auth.startswith("Bearer ") else ""
        query_key = request.query_params.get("api_key", "")
        if token != MCP_API_KEY and query_key != MCP_API_KEY:
            return JSONResponse({"detail": "Unauthorized MCP request"}, status_code=401)
    return await call_next(request)


app.mount("/mcp", mcp.streamable_http_app())
