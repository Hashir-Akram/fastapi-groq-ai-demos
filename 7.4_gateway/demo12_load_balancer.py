"""
demo12_load_balancer.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to route requests across MULTIPLE model "backends" using a
round-robin load balancer, with automatic failover when a
backend errors out.

WHY COMPANIES LOAD-BALANCE AI REQUESTS
------------------------------------------------------------
Real AI products rarely rely on a single model for everything:
  - Different models have different cost/speed/quality trade-offs
    (e.g. a big model for hard questions, a small fast model for
    simple ones).
  - Any single model/provider can have downtime, rate limits, or
    degraded performance - spreading load across several backends
    means one bad backend doesn't take down the whole product.
  - Round-robin (and smarter strategies like least-connections or
    weighted routing) keeps load spread evenly instead of hammering
    one backend while others sit idle.

This demo simulates 3 backends by using 3 DIFFERENT Groq models
(all real, all available on Groq's free tier) as stand-ins for
"3 different servers". The load-balancing LOGIC is identical to
what you'd use for 3 literal different servers/IPs.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- A round-robin index that cycles through backends in order
- Per-backend health tracking (mark unhealthy after repeated errors)
- Automatic failover: if the chosen backend errors, try the next
  healthy one instead of failing the whole request
- Clear logging of which backend handled each request

HOW TO RUN
------------------------------------------------------------
    python demo12_load_balancer.py

Then send several requests in a row and watch the terminal logs
show a different model handling each one, cycling in order:
    for i in 1 2 3 4; do
      curl -s -X POST http://127.0.0.1:8006/ask \
        -H "Content-Type: application/json" \
        -d "{\"question\": \"Say hello in one word.\"}"; echo
    done

WHAT TO OBSERVE
------------------------------------------------------------
- The `handled_by` field in each response cycles through the 3
  models in round-robin order: model A, B, C, A, B, C, ...
- GET /backends shows each backend's health status and request count.
- If a backend is manually marked unhealthy (see /simulate-failure),
  the balancer automatically skips it and uses the next healthy one.
============================================================
"""

import os
from itertools import cycle

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

app = FastAPI(
    title="Module 7 - Demo 12: Load Balancer",
    description="Teaching demo: round-robin routing + failover across multiple model backends.",
    version="1.0.0",
)


class Backend:
    """Represents one 'server' in our load-balanced pool (here: one Groq model)."""

    def __init__(self, name: str):
        self.name = name
        self.healthy = True
        self.request_count = 0
        self.error_count = 0


# ------------------------------------------------------------
# Our simulated pool of 3 backends. In a real system these might
# be 3 different servers, containers, or regions. Here we use 3
# real, distinct Groq models so the demo actually runs end-to-end.
# ------------------------------------------------------------
BACKENDS = [
    Backend("llama-3.3-70b-versatile"),
    Backend("llama-3.1-8b-instant"),
    Backend("gemma2-9b-it"),
]
backend_by_name = {b.name: b for b in BACKENDS}

# `cycle()` gives us an infinite round-robin iterator over the
# backend list: A, B, C, A, B, C, ... forever.
round_robin = cycle(BACKENDS)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    handled_by: str
    attempt_count: int


def next_backend() -> Backend:
    """Advance the round-robin pointer by exactly one position."""
    return next(round_robin)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/backends")
def list_backends():
    """Inspect the health + load distribution across all backends."""
    return {
        b.name: {
            "healthy": b.healthy,
            "request_count": b.request_count,
            "error_count": b.error_count,
        }
        for b in BACKENDS
    }


@app.post("/simulate-failure")
def simulate_failure(backend_name: str):
    """
    Manually mark a backend as unhealthy, to demonstrate the
    load balancer automatically routing around it. Call
    /simulate-recovery to bring it back.
    """
    backend = backend_by_name.get(backend_name)
    if not backend:
        raise HTTPException(status_code=404, detail=f"Unknown backend: {backend_name}")
    backend.healthy = False
    print(f"[load-balancer] ⚠️  {backend_name} manually marked UNHEALTHY")
    return {"backend": backend_name, "healthy": False}


@app.post("/simulate-recovery")
def simulate_recovery(backend_name: str):
    backend = backend_by_name.get(backend_name)
    if not backend:
        raise HTTPException(status_code=404, detail=f"Unknown backend: {backend_name}")
    backend.healthy = True
    print(f"[load-balancer] ✅ {backend_name} marked HEALTHY again")
    return {"backend": backend_name, "healthy": True}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    """
    Round-robin route the question to the next backend in line.
    If that backend is unhealthy or errors, we try the NEXT one
    (up to len(BACKENDS) attempts total) instead of failing outright.
    This is the core "failover" behaviour of a real load balancer.
    """
    last_error = None

    for attempt in range(1, len(BACKENDS) + 1):
        backend = next_backend()

        if not backend.healthy:
            print(f"[load-balancer] skipping unhealthy backend: {backend.name}")
            continue

        print(f"[load-balancer] attempt {attempt}: routing to {backend.name}")
        try:
            completion = client.chat.completions.create(
                model=backend.name,
                messages=[{"role": "user", "content": payload.question}],
                temperature=0.7,
                max_tokens=300,
            )
            backend.request_count += 1
            answer = completion.choices[0].message.content

            print(f"[load-balancer] ✅ {backend.name} handled the request successfully")
            return AskResponse(answer=answer, handled_by=backend.name, attempt_count=attempt)

        except Exception as exc:
            backend.error_count += 1
            last_error = exc
            print(f"[load-balancer] ❌ {backend.name} errored: {exc}. Trying next backend...")
            continue

    # Every backend was unhealthy or errored - nothing left to try.
    raise HTTPException(
        status_code=503,
        detail=f"All backends unavailable. Last error: {last_error}",
    )


if __name__ == "__main__":
    print("Starting demo12_load_balancer on http://127.0.0.1:8006")
    print("Backends (round-robin order):", [b.name for b in BACKENDS])
    print("Try POST /simulate-failure?backend_name=<name> to test automatic failover.")
    uvicorn.run("demo12_load_balancer:app", host="127.0.0.1", port=8006, reload=True)
