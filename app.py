from dotenv import load_dotenv
load_dotenv()

import os
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI(title="Resume Tailor")

# Reads GEMINI_MODEL from Render env vars if set, otherwise defaults to gemini-2.5-flash
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0.2)

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert resume writer. Tailor the Master Profile to the Job Description. Never invent experience. Output clean Markdown."),
    ("human", "MASTER PROFILE:\n{master_profile}\n\nJOB DESCRIPTION:\n{job_description}")
])
writer_chain = writer_prompt | llm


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


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME}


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

        result = await writer_chain.ainvoke({
            "master_profile": profile,
            "job_description": jd,
        })
        return {"tailored_resume": extract_text(result.content)}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")


app.mount("/", StaticFiles(directory="static", html=True), name="static")