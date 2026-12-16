import json
import logging
import os
import time
import uuid
import fitz
import tiktoken
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("resume_analyzer")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing in .env")

client = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(timeout=10000))
MODELS = ["gemini-3.5-flash-lite", "gemini-3-flash", "gemini-3.5-flash"]
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOKENS = 4000
INPUT_COST_PER_M = 0.075
OUTPUT_COST_PER_M = 0.30

app = FastAPI(title="AI Resume Analyzer API", version="1.0.0")


class AnalysisSchema(BaseModel):
    candidate_name: str
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    req_id = str(uuid.uuid4())[:8]
    request.state.request_id = req_id
    start = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - start) * 1000, 1)
    response.headers["X-Request-ID"] = req_id
    logger.info(f"[{req_id}] {request.method} {request.url.path} -> {response.status_code} ({elapsed}ms)")
    return response


def count_tokens(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def extract_resume_text(filename: str, raw_bytes: bytes) -> str:
    ext = os.path.splitext(filename.lower())[1]
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(status_code=415, detail="Unsupported file type. Only .pdf and .txt are allowed.")
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File size exceeds 2MB limit.")

    if ext == ".txt":
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
    else:
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            text = "\n".join(page.get_text("text") for page in doc).strip()
        except Exception:
            raise HTTPException(status_code=400, detail="Corrupted or unreadable PDF file.")

    if not text:
        raise HTTPException(status_code=422, detail="No extractable text found in resume.")
    return text


def call_gemini_with_retry(prompt: str, req_id: str) -> tuple[AnalysisSchema, dict]:
    last_error = None
    for attempt in range(2):
        model_name = MODELS[attempt % len(MODELS)]
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=AnalysisSchema,
                ),
            )
            parsed = AnalysisSchema.model_validate_json(response.text)
            usage = response.usage_metadata
            in_tok = getattr(usage, "prompt_token_count", 0) or 0
            out_tok = getattr(usage, "candidates_token_count", 0) or 0
            tot_tok = getattr(usage, "total_token_count", in_tok + out_tok) or (in_tok + out_tok)
            cost = round((in_tok / 1_000_000) * INPUT_COST_PER_M + (out_tok / 1_000_000) * OUTPUT_COST_PER_M, 6)
            return parsed, {
                "token_usage": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok},
                "estimated_cost_usd": cost,
            }
        except errors.ServerError as e:
            last_error = e
            logger.warning(f"[{req_id}] Upstream 503/ServerError on attempt {attempt + 1}: {e}")
            time.sleep(1)
        except Exception as e:
            last_error = e
            logger.warning(f"[{req_id}] Model/parse error on attempt {attempt + 1}: {e}")
            time.sleep(0.5)

    if isinstance(last_error, errors.ServerError):
        raise HTTPException(status_code=503, detail="LLM service temporarily unavailable after retries.")
    raise HTTPException(status_code=502, detail="Failed to obtain valid structured response from LLM.")


@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-resume-analyzer"}


@app.post("/analyze")
async def analyze_resume(
    request: Request,
    job_description: str = Form(...),
    resume_file: UploadFile | None = File(default=None),
    resume_text: str | None = Form(default=None),
    simulate_error: str | None = Form(default=None),
):
    req_id = getattr(request.state, "request_id", "local")

    if simulate_error == "timeout":
        raise HTTPException(status_code=503, detail="Simulated upstream LLM timeout.")
    if simulate_error == "bad_json":
        raise HTTPException(status_code=502, detail="Simulated malformed JSON from LLM.")

    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    if resume_file is not None and resume_file.filename:
        raw = await resume_file.read()
        extracted_text = extract_resume_text(resume_file.filename, raw)
    elif resume_text and resume_text.strip():
        extracted_text = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide either resume_file (.pdf/.txt) or resume_text.")

    combined = f"{job_description}\n{extracted_text}"
    if count_tokens(combined) > MAX_TOKENS:
        raise HTTPException(status_code=413, detail=f"Input exceeds {MAX_TOKENS} token limit.")

    prompt = (
        "Evaluate the candidate resume strictly on job-relevant technical skills and experience against the job description. "
        "Ignore demographic proxies (name, gender, location, college). Return candidate_name, score (0-100), "
        "matched_skills, missing_skills, and concise reasoning.\n\n"
        f"Job Description:\n{job_description}\n\nResume:\n{extracted_text}"
    )

    result, metrics = call_gemini_with_retry(prompt, req_id)
    return {
        "request_id": req_id,
        **result.model_dump(),
        **metrics,
    }