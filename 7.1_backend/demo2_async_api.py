"""
demo2_async_api.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How `async`/`await` lets a single FastAPI server handle many
slow, I/O-bound LLM calls CONCURRENTLY instead of one-at-a-time,
and how to fan a single question out to multiple LLM calls in
parallel using `asyncio.gather`.

WHY ASYNC MATTERS FOR AI APIS
------------------------------------------------------------
Calling an LLM is I/O-bound: your code sends an HTTP request to
Groq's servers and then just WAITS for a response (often 1-5
seconds). During that wait, a normal ("sync") Python function
blocks the entire thread - nothing else can happen.

`async def` + `await` let Python's event loop suspend a task
while it's waiting on network I/O and go do OTHER work in the
meantime (e.g. start a second, unrelated request). This is the
difference between:

    SEQUENTIAL (sync):  call1 [====2s====] call2 [====2s====] call3 [====2s====]
                         total ~= 6 seconds

    PARALLEL (async):   call1 [====2s====]
                         call2 [====2s====]   <- all start at once
                         call3 [====2s====]
                         total ~= 2 seconds (limited by the SLOWEST call)

For a single request that needs 3 independent LLM calls (e.g.
"ask 3 different expert perspectives"), running them in parallel
with `asyncio.gather` turns a 3x latency penalty into roughly a
1x latency penalty. This is one of the single highest-leverage
optimizations you can make in an AI backend.

THE EVENT LOOP, BRIEFLY
------------------------------------------------------------
Python's asyncio event loop is a single-threaded scheduler. It
runs one "task" until that task hits an `await` on something
slow (like network I/O), at which point it parks that task and
switches to another ready task. It keeps juggling tasks like
this until they all complete. This gives you high concurrency
WITHOUT the complexity of real multi-threading.

HOW TO RUN
------------------------------------------------------------
    python demo2_async_api.py

Then open http://127.0.0.1:8001/docs and try:
    POST /ask-parallel   {"question": "Should I use SQL or NoSQL?"}
    POST /ask-sequential  (same body) - for timing comparison

WHAT TO OBSERVE
------------------------------------------------------------
- Watch the terminal logs: /ask-parallel starts all 3 Groq calls
  within milliseconds of each other, while /ask-sequential visibly
  waits for each call to fully finish before starting the next.
- Check the `elapsed_seconds` field in each response: parallel
  should be roughly as fast as the SLOWEST single call, while
  sequential is roughly the SUM of all three calls.
============================================================
"""

import os
import time

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI  # <-- async-flavoured client, note the "Async" prefix
from pydantic import BaseModel, Field
import asyncio

load_dotenv()

# ------------------------------------------------------------
# AsyncOpenAI is the non-blocking counterpart of OpenAI().
# Every method (e.g. chat.completions.create) returns an
# awaitable, so we call it with `await` inside `async def`
# endpoints. This is what unlocks concurrency.
# ------------------------------------------------------------
client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "llama-3.3-70b-versatile"

app = FastAPI(
    title="Module 7 - Demo 2: Async Parallel LLM Calls",
    description="Teaching demo: async/await + asyncio.gather for concurrent Groq calls.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class PerspectiveAnswer(BaseModel):
    perspective: str
    answer: str


class MultiPerspectiveResponse(BaseModel):
    question: str
    elapsed_seconds: float
    mode: str
    perspectives: list[PerspectiveAnswer]


# Three different "personas" we ask the SAME question, so
# students can clearly see 3 independent LLM calls happening.
PERSPECTIVES = [
    ("Optimist", "Answer as an optimistic, opportunity-focused expert."),
    ("Skeptic", "Answer as a cautious, risk-focused skeptic who looks for downsides."),
    ("Pragmatist", "Answer as a pragmatic engineer focused on practical trade-offs."),
]


async def get_perspective(question: str, name: str, system_prompt: str) -> PerspectiveAnswer:
    """Make ONE async Groq call for a single perspective."""
    print(f"  -> [{name}] request started at t={time.perf_counter():.2f}")
    completion = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.7,
        max_tokens=300,
    )
    print(f"  <- [{name}] request finished at t={time.perf_counter():.2f}")
    return PerspectiveAnswer(perspective=name, answer=completion.choices[0].message.content)


@app.post("/ask-parallel", response_model=MultiPerspectiveResponse)
async def ask_parallel(payload: AskRequest):
    """
    Fires all 3 perspective calls at once using asyncio.gather.
    gather() schedules every coroutine concurrently and waits
    until ALL of them are done, returning results in the same
    order they were given (not necessarily the order they finish).
    """
    print(f"\n[/ask-parallel] question={payload.question!r}")
    start = time.perf_counter()

    try:
        tasks = [
            get_perspective(payload.question, name, prompt)
            for name, prompt in PERSPECTIVES
        ]
        # KEY LINE: all 3 coroutines run CONCURRENTLY, not one after another.
        results = await asyncio.gather(*tasks)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    elapsed = time.perf_counter() - start
    print(f"[/ask-parallel] total elapsed = {elapsed:.2f}s\n")

    return MultiPerspectiveResponse(
        question=payload.question,
        elapsed_seconds=round(elapsed, 2),
        mode="parallel (asyncio.gather)",
        perspectives=list(results),
    )


@app.post("/ask-sequential", response_model=MultiPerspectiveResponse)
async def ask_sequential(payload: AskRequest):
    """
    Same 3 calls, but awaited ONE AT A TIME. This is intentionally
    slow so students can compare elapsed_seconds against
    /ask-parallel using the exact same question.
    """
    print(f"\n[/ask-sequential] question={payload.question!r}")
    start = time.perf_counter()

    results = []
    try:
        for name, prompt in PERSPECTIVES:
            # Awaiting inside a loop, one at a time, forces each
            # call to fully finish before the next one even starts.
            result = await get_perspective(payload.question, name, prompt)
            results.append(result)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")

    elapsed = time.perf_counter() - start
    print(f"[/ask-sequential] total elapsed = {elapsed:.2f}s\n")

    return MultiPerspectiveResponse(
        question=payload.question,
        elapsed_seconds=round(elapsed, 2),
        mode="sequential (one await at a time)",
        perspectives=results,
    )


if __name__ == "__main__":
    print("Starting demo2_async_api on http://127.0.0.1:8001")
    print("Try POST /ask-parallel then POST /ask-sequential with the same question")
    print("and compare the 'elapsed_seconds' field in each JSON response.")
    uvicorn.run("demo2_async_api:app", host="127.0.0.1", port=8001, reload=True)
