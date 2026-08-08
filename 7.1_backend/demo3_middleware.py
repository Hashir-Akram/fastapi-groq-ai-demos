"""
demo3_middleware.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
What middleware is, and why it's the backbone of every
production-grade API.

WHAT IS MIDDLEWARE?
------------------------------------------------------------
Middleware is code that runs on EVERY request, wrapped around
your actual route handlers, like layers of an onion:

    request  -> [Middleware 1] -> [Middleware 2] -> [route handler]
    response <- [Middleware 1] <- [Middleware 2] <- [route handler]

Each middleware can:
  - inspect/modify the incoming request before it reaches your code
  - inspect/modify the outgoing response before it reaches the client
  - short-circuit the whole thing (e.g. reject unauthenticated requests)

Instead of copy-pasting "log this", "time this", "catch errors"
into every single endpoint, you write it ONCE as middleware and
it automatically applies everywhere. This is how production APIs
implement cross-cutting concerns: logging, auth, rate limiting,
CORS, compression, tracing, and metrics.

CONCEPT DEMONSTRATED
------------------------------------------------------------
1. Request logging middleware (method, path, timestamp)
2. Timing middleware -> adds an `X-Response-Time` header
3. Request ID middleware -> adds an `X-Request-ID` header
4. Global exception handling -> converts ANY unhandled crash
   into a clean, consistent JSON error instead of a raw 500
   stack trace leaking to the client.

HOW TO RUN
------------------------------------------------------------
    python demo3_middleware.py

Then try, in your browser or curl:
    curl -i http://127.0.0.1:8002/health
    curl -i http://127.0.0.1:8002/crash        <- triggers our error handler
    curl -X POST http://127.0.0.1:8002/ask -H "Content-Type: application/json" \
         -d "{\"question\": \"What is middleware?\"}"

WHAT TO OBSERVE
------------------------------------------------------------
- Every response includes `X-Response-Time` and `X-Request-ID`
  headers (use `curl -i` to see response headers).
- The terminal prints a structured log line for every request.
- Hitting /crash returns a clean 500 JSON body - NOT a scary
  Python traceback - because our exception-handling middleware
  caught it.
============================================================
"""

import os
import time
import uuid
from datetime import datetime, timezone

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

app = FastAPI(
    title="Module 7 - Demo 3: Middleware",
    description="Teaching demo: logging, timing, request IDs, and global error handling.",
    version="1.0.0",
)


# ============================================================
# MIDDLEWARE #1: Request ID + Timing + Logging
# ------------------------------------------------------------
# FastAPI (via Starlette) lets you register a single function
# as middleware with @app.middleware("http"). It receives the
# incoming `request` and a `call_next` function that passes
# control down the chain to the next middleware / route handler.
# ============================================================
@app.middleware("http")
async def logging_and_timing_middleware(request: Request, call_next):
    # --- Before the request is handled ---
    request_id = str(uuid.uuid4())[:8]     # short id, easy to eyeball in logs
    start_time = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()

    print(f"[{request_id}] --> {request.method} {request.url.path} at {timestamp}")

    # --- Hand off control to the next layer (eventually the route) ---
    response = await call_next(request)

    # --- After the request is handled (response is ready) ---
    duration_ms = (time.perf_counter() - start_time) * 1000

    # Attach custom headers so CLIENTS can also see this metadata,
    # not just our server-side logs.
    response.headers["X-Response-Time"] = f"{duration_ms:.2f}ms"
    response.headers["X-Request-ID"] = request_id

    print(
        f"[{request_id}] <-- {response.status_code} "
        f"{request.method} {request.url.path} ({duration_ms:.2f}ms)"
    )

    return response


# ============================================================
# MIDDLEWARE #2 (as an exception handler): Global error catcher
# ------------------------------------------------------------
# `@app.exception_handler(Exception)` is technically not
# "middleware" in the Starlette sense, but it plays the exact
# same architectural role: a single place that intercepts ANY
# unhandled exception raised anywhere in our route handlers and
# converts it into a safe, consistent JSON response instead of
# letting a raw traceback (which may leak internals) reach the
# client.
# ============================================================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    print(f"[UNHANDLED ERROR] {request.method} {request.url.path} -> {exc!r}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "Something went wrong on our end. Please try again.",
            # In a real product you would NOT include str(exc) in the
            # client-facing response (info leakage). We show it here
            # only for teaching purposes.
            "debug_detail": str(exc),
        },
    )


# ------------------------------------------------------------
# Pydantic models
# ------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str


# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": payload.question}],
            temperature=0.7,
            max_tokens=1000,
        )
        return AskResponse(answer=completion.choices[0].message.content)
    except Exception as exc:
        # Even here, if something unexpected happens, our global
        # exception handler above is the final safety net.
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")


@app.get("/crash")
def crash():
    """
    Deliberately raises an unhandled exception so students can see
    global_exception_handler() catch it and return a clean 500
    JSON body instead of an ugly traceback.
    """
    raise RuntimeError("Deliberate crash to demonstrate the global error handler!")


if __name__ == "__main__":
    print("Starting demo3_middleware on http://127.0.0.1:8002")
    print("Try: curl -i http://127.0.0.1:8002/health")
    print("Try: curl -i http://127.0.0.1:8002/crash   (watch the clean JSON error)")
    uvicorn.run("demo3_middleware:app", host="127.0.0.1", port=8002, reload=True)
