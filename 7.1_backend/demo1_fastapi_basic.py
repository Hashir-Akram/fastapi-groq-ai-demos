"""
demo1_fastapi_basic.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
The absolute fundamentals of exposing an LLM (Groq) behind a
REST API built with FastAPI.

WHAT IS A REST API, AND WHY FASTAPI?
------------------------------------------------------------
A REST API is a set of HTTP endpoints (URLs) that a client
(browser, mobile app, another server, curl, Postman...) can
call using standard HTTP verbs:
    GET    -> read/fetch something (no side effects)
    POST   -> create something / trigger an action
    PUT    -> replace something
    DELETE -> remove something

Instead of shipping your AI model inside every app, you put it
behind an API. Any client, in any language, can then talk to
your AI logic over plain HTTP + JSON. This is exactly how
products like ChatGPT, Groq, and OpenAI expose their models.

FastAPI is the framework of choice here because it gives us,
almost for free:
    - Automatic request validation (via Pydantic models)
    - Automatic interactive docs at /docs (Swagger UI)
    - Native async support (crucial for I/O-bound AI calls)
    - Type-hint-based editor autocompletion & fewer bugs

CONCEPT DEMONSTRATED
------------------------------------------------------------
- Defining Pydantic models for request/response validation
- Wiring a FastAPI endpoint to the Groq LLM (OpenAI-compatible)
- Correct HTTP status codes and error handling

HOW TO RUN
------------------------------------------------------------
    python demo1_fastapi_basic.py

Then open the auto-generated interactive docs in your browser:
    http://127.0.0.1:8000/docs

WHAT TO OBSERVE
------------------------------------------------------------
- Visit /health -> instant JSON status, no LLM call involved.
- Try /ask with a question in the Swagger UI "Try it out" panel.
- Try /summarise with a long paragraph pasted in.
- Try /ask with an EMPTY question -> FastAPI + Pydantic reject
  it automatically with a 422 Unprocessable Entity, before our
  code even runs. That's the power of request validation.
============================================================
"""

import os

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

# ------------------------------------------------------------
# 1) Load environment variables from a local .env file.
#    This keeps secrets (API keys) out of source code / git.
# ------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------
# 2) Create the Groq client.
#    Groq exposes an OpenAI-COMPATIBLE API, so we reuse the
#    official `openai` Python SDK and simply point it at
#    Groq's base_url instead of OpenAI's. Nothing else changes.
# ------------------------------------------------------------
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "llama-3.3-70b-versatile"

# ------------------------------------------------------------
# 3) Create the FastAPI app instance. This object is the
#    entry point for every route we define below.
# ------------------------------------------------------------
app = FastAPI(
    title="Module 7 - Demo 1: Basic FastAPI + Groq",
    description="Teaching demo: a minimal REST API wrapping the Groq LLM.",
    version="1.0.0",
)


# ------------------------------------------------------------
# Pydantic models -> these define the SHAPE of valid requests
# and responses. FastAPI uses them to:
#   - validate incoming JSON automatically
#   - serialize outgoing JSON automatically
#   - generate the OpenAPI schema shown at /docs
# ------------------------------------------------------------
class AskRequest(BaseModel):
    # `...` means required. min_length/max_length are validation
    # rules enforced BEFORE our endpoint code ever runs.
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask the LLM.",
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str


class SummariseRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="The text to summarise.",
    )
    max_sentences: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Roughly how many sentences the summary should be.",
    )


class SummariseResponse(BaseModel):
    original_length_chars: int
    summary: str


class HealthResponse(BaseModel):
    status: str
    groq_key_configured: bool
    model: str


# ------------------------------------------------------------
# GET /health
# A "liveness" endpoint. Load balancers, container orchestrators
# (Kubernetes, Docker Swarm) and uptime monitors hit this
# constantly to check the service is alive. It should NEVER
# call the LLM -> it must stay instant and free.
# ------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        groq_key_configured=bool(os.getenv("GROQ_API_KEY")),
        model=MODEL,
    )


# ------------------------------------------------------------
# POST /ask
# Sends a single question to Groq and returns the answer.
# ------------------------------------------------------------
@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    print(f"[/ask] received question: {payload.question!r}")

    try:
        # `chat.completions.create` is the standard OpenAI-style
        # call. Because Groq speaks the same protocol, this line
        # is IDENTICAL to what you'd write for real OpenAI - only
        # the client's base_url differs.
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a concise, helpful assistant."},
                {"role": "user", "content": payload.question},
            ],
            temperature=0.7,   # 0.7 = a little creative, good for general Q&A
            max_tokens=1000,
        )
        answer = completion.choices[0].message.content

    except Exception as exc:
        # Never let a raw exception/stack trace leak to the client.
        # Convert it into a clean, predictable HTTP error instead.
        print(f"[/ask] ERROR calling Groq: {exc}")
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    return AskResponse(question=payload.question, answer=answer, model=MODEL)


# ------------------------------------------------------------
# POST /summarise
# Summarises arbitrary pasted text via Groq.
# ------------------------------------------------------------
@app.post("/summarise", response_model=SummariseResponse)
def summarise(payload: SummariseRequest):
    print(f"[/summarise] received {len(payload.text)} chars of text")

    prompt = (
        f"Summarise the following text in about {payload.max_sentences} "
        f"sentences. Be faithful to the source, do not add new facts.\n\n"
        f"TEXT:\n{payload.text}"
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an expert summariser."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,  # 0.1 = low creativity, high faithfulness for factual tasks
            max_tokens=1000,
        )
        summary = completion.choices[0].message.content

    except Exception as exc:
        print(f"[/summarise] ERROR calling Groq: {exc}")
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    return SummariseResponse(
        original_length_chars=len(payload.text),
        summary=summary,
    )


# ------------------------------------------------------------
# Standard "run this file directly" entrypoint.
# `uvicorn` is the ASGI server that actually runs FastAPI apps.
# reload=True auto-restarts the server whenever you save a
# change to this file - very handy while learning/experimenting.
# ------------------------------------------------------------
if __name__ == "__main__":
    print("Starting demo1_fastapi_basic on http://127.0.0.1:8000")
    print("Interactive docs available at http://127.0.0.1:8000/docs")
    uvicorn.run("demo1_fastapi_basic:app", host="127.0.0.1", port=8000, reload=True)
