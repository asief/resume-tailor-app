from dotenv import load_dotenv
load_dotenv()

from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="Resume Tailor")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert resume writer. Tailor the Master Profile to the Job Description. Never invent experience. Output clean Markdown."),
    ("human", "MASTER PROFILE:\n{master_profile}\n\nJOB DESCRIPTION:\n{job_description}")
])
writer_chain = writer_prompt | llm | StrOutputParser()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/tailor-resume")
async def tailor_resume(
    master_profile_file: Optional[UploadFile] = File(None),
    master_profile_text: Optional[str] = Form(None),
    job_description_file: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None),
):
    profile = (await master_profile_file.read()).decode("utf-8") if master_profile_file and master_profile_file.filename else (master_profile_text or "")
    jd = (await job_description_file.read()).decode("utf-8") if job_description_file and job_description_file.filename else (job_description_text or "")

    if not profile.strip() or not jd.strip():
        raise HTTPException(status_code=400, detail="Both Master Profile and Job Description are required.")

    tailored_text = await writer_chain.ainvoke({
        "master_profile": profile,
        "job_description": jd,
    })
    return {"tailored_resume": tailored_text}

app.mount("/", StaticFiles(directory="static", html=True), name="static")