# Module 7 — AI Application Development and APIs

A complete, runnable set of 16 teaching demos covering how to build,
serve, stream, secure, and scale AI-powered applications with a
real (free-tier) LLM: **Groq's `llama-3.3-70b-versatile`**, accessed
through the OpenAI-compatible SDK.

By the end of this module you will have hands-on experience with:
FastAPI REST APIs, async/parallel LLM calls, middleware, SSE and
WebSocket streaming, Streamlit and Gradio frontends, API gateways,
load balancing, JWT authentication, and multi-step AI automation
pipelines.

---

## 1. Setup (one-time)

### 1.1 Install dependencies

```bash
cd module7
pip install -r requirements.txt
```

### 1.2 Configure your Groq API key

1. Get a **free** API key at https://console.groq.com/keys
2. Copy the example env file and fill it in:

```bash
cp .env.example .env
```

```
GROQ_API_KEY=your_groq_api_key_here
JWT_SECRET_KEY=module7-demo-secret-change-me
```

Every demo loads `.env` automatically via `python-dotenv` — you only
need to do this once. **Never commit your real `.env` file.**

### 1.3 Groq client pattern (used in every file)

```python
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
model = "llama-3.3-70b-versatile"
```

Groq exposes an **OpenAI-compatible** API, so the official `openai`
Python SDK is reused unchanged — only the `base_url` differs. This
means everything you learn here transfers directly to OpenAI,
Azure OpenAI, or any other OpenAI-compatible provider.

---

## 2. How the project is organised

```
module7/
├── requirements.txt
├── .env.example
├── README.md
├── 7.1_backend/      FastAPI fundamentals: REST, async, middleware, streaming
├── 7.2_frontend/     Streamlit + Gradio user interfaces
├── 7.3_realtime/     WebSockets and live token streaming
├── 7.4_gateway/      Rate limiting, caching, load balancing, JWT auth
└── 7.5_enterprise/   Full assistant, code copilot, automation pipeline
```

**Every file runs independently with ONE command**, except:
`7.3_realtime/demo9_websocket_client.py` requires
`7.3_realtime/demo8_websocket_server.py` to already be running
(clearly noted in both files' docstrings).

FastAPI demos each run on their **own port** (8000–8007) so you can
run several at once without conflicts. Streamlit/Gradio demos each
pick their own default port automatically.

---

## 3. Running each demo

### 7.1 — Backend fundamentals

| File | Command | Port |
|---|---|---|
| `demo1_fastapi_basic.py` | `python 7.1_backend/demo1_fastapi_basic.py` | 8000 |
| `demo2_async_api.py` | `python 7.1_backend/demo2_async_api.py` | 8001 |
| `demo3_middleware.py` | `python 7.1_backend/demo3_middleware.py` | 8002 |
| `demo4_streaming.py` | `python 7.1_backend/demo4_streaming.py` | 8003 |

- **demo1**: open `http://127.0.0.1:8000/docs`, try `/health`, `/ask`, `/summarise`.
  *Observe*: sending an empty question is rejected automatically (422) by Pydantic validation, before your code even runs.
- **demo2**: `POST /ask-parallel` vs `POST /ask-sequential` with the same question.
  *Observe*: `elapsed_seconds` in the parallel response is close to the SLOWEST single call; sequential is close to the SUM of all three.
- **demo3**: `curl -i http://127.0.0.1:8002/health` and `curl -i http://127.0.0.1:8002/crash`.
  *Observe*: every response has `X-Response-Time` / `X-Request-ID` headers; `/crash` returns a clean JSON error, not a raw traceback.
- **demo4**: start the server, then in a second terminal run
  `python 7.1_backend/demo4_streaming.py client "Explain quantum computing simply"`.
  *Observe*: tokens print one at a time as they arrive, not all at once.

**Learning outcomes:** REST fundamentals, Pydantic validation, async/await & `asyncio.gather`, middleware, SSE streaming.

---

### 7.2 — Frontend UIs

| File | Command |
|---|---|
| `demo5_streamlit_app.py` | `streamlit run 7.2_frontend/demo5_streamlit_app.py` |
| `demo6_gradio_app.py` | `python 7.2_frontend/demo6_gradio_app.py` |
| `demo7_dashboard.py` | `streamlit run 7.2_frontend/demo7_dashboard.py` |

- **demo5**: chat UI with memory, sidebar temperature/max_tokens sliders, token count per reply, and "Export chat as .txt".
  *Observe*: set temperature to 0 and ask a factual question twice — answers stay nearly identical.
- **demo6**: open the local URL Gradio prints (usually `http://127.0.0.1:7860`). 3 tabs: Chat, Text Transformer, Code Explainer.
  *Observe*: switching the Persona dropdown changes the chat tone immediately.
- **demo7**: click "Simulate random query" a few times.
  *Observe*: the bar chart (queries by topic), line chart (response time), and live query log table all update.

**Learning outcomes:** building AI UIs without HTML/CSS/JS, `st.session_state` as app memory, Gradio `Blocks`/`Tab` layouts.

---

### 7.3 — Real-time streaming

| File | Command |
|---|---|
| `demo8_websocket_server.py` | `python 7.3_realtime/demo8_websocket_server.py` (port 8004) |
| `demo9_websocket_client.py` | `python 7.3_realtime/demo9_websocket_client.py` (⚠️ needs demo8 running) |
| `demo10_streaming_tokens.py` | `python 7.3_realtime/demo10_streaming_tokens.py` |

- **demo8 + demo9**: run demo8 in one terminal, demo9 in another.
  *Observe*: a welcome message arrives the instant you connect; tokens stream in live over the same open connection across multiple questions.
- **demo10**: no server needed — just run it directly.
  *Observe*: the non-streaming section prints nothing until the full answer is ready; the streaming section prints a typewriter effect; the final table compares "time to first token" between the two modes.

**Learning outcomes:** WebSockets vs SSE vs REST, connection managers, perceived-latency vs total-latency.

---

### 7.4 — API Gateway patterns

| File | Command | Port |
|---|---|---|
| `demo11_api_gateway.py` | `python 7.4_gateway/demo11_api_gateway.py` | 8005 |
| `demo12_load_balancer.py` | `python 7.4_gateway/demo12_load_balancer.py` | 8006 |
| `demo13_auth.py` | `python 7.4_gateway/demo13_auth.py` | 8007 |

- **demo11**: send 6 requests in under a minute.
  *Observe*: the 6th gets `429 Too Many Requests`; asking the same question twice returns `"cached": true` instantly the second time; `GET /usage` shows per-IP counts.
- **demo12**: send several requests in a row.
  *Observe*: `handled_by` cycles through 3 different Groq models in round-robin order; `POST /simulate-failure?backend_name=...` demonstrates automatic failover.
- **demo13**: `POST /token` (form fields `username=admin&password=password123`) to get a JWT, then call `GET /me` with `Authorization: Bearer <token>`.
  *Observe*: no/garbled token → `401 Unauthorized`; decode your token at jwt.io to see the header.payload.signature structure.

**Learning outcomes:** rate limiting, response caching, failover/load balancing, stateless JWT authentication.

---

### 7.5 — Enterprise AI applications

| File | Command |
|---|---|
| `demo14_ai_assistant.py` | `streamlit run 7.5_enterprise/demo14_ai_assistant.py` |
| `demo15_ai_copilot.py` | `streamlit run 7.5_enterprise/demo15_ai_copilot.py` |
| `demo16_ai_automation.py` | `streamlit run 7.5_enterprise/demo16_ai_automation.py` |

- **demo14**: pick a persona, chat a few turns, click "Summarise chat", export as JSON.
  *Observe*: total token usage grows in the sidebar; switching personas mid-chat changes tone instantly.
- **demo15**: 4 tabs — Explain / Fix Bug / Generate / Review. Paste code or describe what you want.
  *Observe*: each tab produces differently structured output because each uses a task-specific prompt.
- **demo16**: paste an article, click "Run Pipeline".
  *Observe*: the progress bar and `st.status` block advance through 3 sequential LLM calls (Extract → Analyse → Generate), with each step's raw output inspectable in an expander before the final report is assembled.

**Learning outcomes:** persistent multi-turn memory, persona-driven system prompts, task-specific prompt engineering, chaining LLM calls into a pipeline.

---

## 4. Design notes / conventions used throughout

- **Temperature**: `0.7` for creative/conversational tasks, `0.1` for factual/code tasks (per-file, documented inline).
- **max_tokens**: `1000` for most chat responses, `2000` for code generation.
- **No database anywhere** — all state (chat history, rate-limit counters, cache, usage stats) lives in memory (`st.session_state` or plain Python dicts), so every demo runs with zero infra setup.
- **Groq only** — no OpenAI-direct, no Anthropic, no other paid API calls anywhere in this module.
- **Embeddings**, if you extend these demos, should use `sentence-transformers` (`all-MiniLM-L6-v2`) — free and local, no API key required.

## 5. Troubleshooting

- `AuthenticationError` / 401 from Groq → check `GROQ_API_KEY` is set correctly in `.env` and that you copied `.env.example` to `.env` (not left it as the example filename).
- `Address already in use` → another demo (or a previous run) is already bound to that port; stop it first or edit the `port=` value in that file's `__main__` block.
- Streamlit app looks blank / errors on import → re-run `pip install -r requirements.txt` inside the same environment you're launching `streamlit` from.
