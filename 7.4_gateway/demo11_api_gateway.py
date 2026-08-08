"""
demo11_api_gateway.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a minimal "API Gateway" in front of an LLM provider:
a layer that adds rate limiting, input validation, response
caching, and usage tracking BEFORE a request is allowed to
reach (and cost money on) the actual Groq API.

WHY A GATEWAY IN FRONT OF AN LLM API?
------------------------------------------------------------
Calling an LLM costs money and time per request. Real products
put a gateway in front of the raw model API to:
  - stop abusive/runaway clients (RATE LIMITING)
  - reject garbage input before paying for a model call (VALIDATION)
  - avoid paying twice for the identical question (CACHING)
  - know who is using how much, for billing/quotas (USAGE TRACKING)

This demo implements all four with plain in-memory Python data
structures (dicts/lists) - no Redis or database required. In a
real production system you'd back this with Redis (for rate
limits/cache shared across multiple server instances), but the
CONCEPTS are identical.

CONCEPT DEMONSTRATED
------------------------------------------------------------
1. Rate limiting: max 5 requests / 60 seconds per client IP
   (sliding window, stored in a dict of IP -> list[timestamps])
2. Validation: reject empty prompts or prompts over a length cap
3. Caching: identical question within 60s returns the CACHED
   answer instantly, with zero additional LLM cost
4. Usage tracking: running request count per client IP

HOW TO RUN
------------------------------------------------------------
    python demo11_api_gateway.py

Then hammer the endpoint to see rate limiting kick in:
    for i in 1 2 3 4 5 6; do
      curl -s -X POST http://127.0.0.1:8005/ask \
        -H "Content-Type: application/json" \
        -d "{\"question\": \"What is 2+2?\"}"; echo
    done

WHAT TO OBSERVE
------------------------------------------------------------
- The first 5 requests within a minute succeed (HTTP 200).
- The 6th request within that same 60s window gets HTTP 429
  "Too Many Requests" with a `Retry-After` hint.
- Asking the SAME question twice in a row: the 2nd response
  includes `"cached": true` and returns almost instantly.
- GET /usage shows a per-IP request count.
============================================================
"""

import hashlib
import os
import time
from collections import defaultdict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "llama-3.3-70b-versatile"

app = FastAPI(
    title="Module 7 - Demo 11: API Gateway",
    description="Teaching demo: rate limiting, validation, caching, and usage tracking in front of Groq.",
    version="1.0.0",
)

# ------------------------------------------------------------
# Gateway configuration constants
# ------------------------------------------------------------
RATE_LIMIT_MAX_REQUESTS = 5
RATE_LIMIT_WINDOW_SECONDS = 60
CACHE_TTL_SECONDS = 60
MAX_PROMPT_LENGTH = 500

# ------------------------------------------------------------
# All in-memory "gateway state". In production these would live
# in Redis so multiple server instances share the same view.
# ------------------------------------------------------------
request_timestamps: dict[str, list[float]] = defaultdict(list)  # IP -> [timestamps]
usage_counts: dict[str, int] = defaultdict(int)                  # IP -> total request count
response_cache: dict[str, dict] = {}                              # question_hash -> {answer, expires_at}


class AskRequest(BaseModel):
    question: str = Field(..., description="The question to ask the LLM.")


class AskResponse(BaseModel):
    answer: str
    cached: bool
    client_ip: str
    requests_remaining_in_window: int


def get_client_ip(request: Request) -> str:
    # request.client.host is the connecting IP as seen by Uvicorn.
    # In production behind a real proxy you'd read X-Forwarded-For instead.
    return request.client.host if request.client else "unknown"


def check_rate_limit(client_ip: str) -> int:
    """
    Sliding-window rate limiter. Keeps only timestamps from within
    the last RATE_LIMIT_WINDOW_SECONDS, and rejects the request if
    that count already reached the max. Returns requests remaining.
    """
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS

    # Drop timestamps older than the window - this is what makes it
    # a SLIDING window rather than a fixed one.
    recent = [ts for ts in request_timestamps[client_ip] if ts > window_start]
    request_timestamps[client_ip] = recent

    if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: max {RATE_LIMIT_MAX_REQUESTS} requests "
                f"per {RATE_LIMIT_WINDOW_SECONDS}s. Try again shortly."
            ),
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)},
        )

    recent.append(now)
    request_timestamps[client_ip] = recent
    return RATE_LIMIT_MAX_REQUESTS - len(recent)


def validate_prompt(question: str):
    """Reject garbage input BEFORE it costs us an LLM call."""
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(question) > MAX_PROMPT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Question too long ({len(question)} chars). Max is {MAX_PROMPT_LENGTH}.",
        )


def cache_key_for(question: str) -> str:
    # Hash the (lowercased, trimmed) question so trivially different
    # casing/whitespace still hits the same cache entry.
    normalized = question.strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()


def get_cached_answer(question: str) -> str | None:
    key = cache_key_for(question)
    entry = response_cache.get(key)
    if entry and entry["expires_at"] > time.time():
        return entry["answer"]
    return None


def store_in_cache(question: str, answer: str):
    key = cache_key_for(question)
    response_cache[key] = {"answer": answer, "expires_at": time.time() + CACHE_TTL_SECONDS}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    client_ip = get_client_ip(request)

    # --- Gateway layer 1: validation ---
    validate_prompt(payload.question)

    # --- Gateway layer 2: rate limiting ---
    remaining = check_rate_limit(client_ip)

    # --- Gateway layer 3: usage tracking ---
    usage_counts[client_ip] += 1

    # --- Gateway layer 4: caching ---
    cached_answer = get_cached_answer(payload.question)
    if cached_answer is not None:
        print(f"[gateway] CACHE HIT for {client_ip}: {payload.question!r}")
        return AskResponse(
            answer=cached_answer,
            cached=True,
            client_ip=client_ip,
            requests_remaining_in_window=remaining,
        )

    print(f"[gateway] CACHE MISS - calling Groq for {client_ip}: {payload.question!r}")
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": payload.question}],
            temperature=0.7,
            max_tokens=500,
        )
        answer = completion.choices[0].message.content
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    store_in_cache(payload.question, answer)

    return AskResponse(
        answer=answer,
        cached=False,
        client_ip=client_ip,
        requests_remaining_in_window=remaining,
    )


@app.get("/usage")
def usage():
    """Simple usage report: how many requests each client IP has made."""
    return {"usage_by_ip": dict(usage_counts), "cached_questions": len(response_cache)}


if __name__ == "__main__":
    print("Starting demo11_api_gateway on http://127.0.0.1:8005")
    print(f"Rate limit: {RATE_LIMIT_MAX_REQUESTS} requests / {RATE_LIMIT_WINDOW_SECONDS}s per IP")
    print(f"Cache TTL: {CACHE_TTL_SECONDS}s per unique question")
    uvicorn.run("demo11_api_gateway:app", host="127.0.0.1", port=8005, reload=True)
