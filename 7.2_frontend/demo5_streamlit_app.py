"""
demo5_streamlit_app.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a full chat UI in pure Python using Streamlit,
backed directly by the Groq LLM - no separate backend server
needed for this demo (Streamlit calls Groq directly).

WHY STREAMLIT FOR AI FRONTENDS?
------------------------------------------------------------
Streamlit turns a single Python script into a web app just by
calling `st.*` functions top-to-bottom. There's no HTML/CSS/JS
to write. It's the fastest way to build an internal tool, demo,
or prototype UI for an AI feature - which is exactly why it's
so popular for AI/ML teams.

Streamlit's execution model: EVERY time the user interacts with
a widget (types in chat, moves a slider...), Streamlit re-runs
your ENTIRE script top to bottom. `st.session_state` is how you
persist data (like chat history) ACROSS these re-runs.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- st.chat_message / st.chat_input for a real chat UI
- st.session_state as in-memory conversation storage
- Sidebar widgets to control temperature / max_tokens
- st.spinner as a "typing..." indicator
- Rough token counting per response
- Exporting the whole conversation as a downloadable .txt file

HOW TO RUN
------------------------------------------------------------
    streamlit run demo5_streamlit_app.py

WHAT TO OBSERVE
------------------------------------------------------------
- Type a message -> see your message appear instantly, then a
  "Thinking..." spinner, then the assistant's reply.
- Change "Temperature" in the sidebar to 0.0 and ask the same
  factual question twice -> answers become very consistent.
  Set it to 1.0 and ask a creative question -> answers vary more.
- Click "Export chat as .txt" to download the full transcript.
- Click "Clear conversation" to reset st.session_state.
============================================================
"""

import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

# ------------------------------------------------------------
# Page config MUST be the first Streamlit command in the script.
# ------------------------------------------------------------
st.set_page_config(page_title="Module 7 - Groq Chat", page_icon="💬", layout="centered")


@st.cache_resource
def get_client() -> OpenAI:
    """
    st.cache_resource caches this across ALL Streamlit re-runs
    (and all users of the app), so we don't recreate a brand new
    OpenAI client object on every keystroke - just once per session.
    """
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


client = get_client()

# ------------------------------------------------------------
# st.session_state persists data ACROSS Streamlit re-runs, for
# as long as the browser tab stays open. Without this, the chat
# history would reset to empty every time the user sent a message
# (because the whole script re-executes on every interaction).
# ------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful, friendly AI assistant."}
    ]

if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0

# ------------------------------------------------------------
# SIDEBAR: model settings
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model Settings")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.5,
        value=0.7,
        step=0.1,
        help="Lower = more focused/deterministic. Higher = more creative/random.",
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=100,
        max_value=2000,
        value=1000,
        step=100,
        help="Upper limit on how long the assistant's reply can be.",
    )

    st.divider()
    st.metric("Total tokens used this session", st.session_state.total_tokens)

    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = [
            {"role": "system", "content": "You are a helpful, friendly AI assistant."}
        ]
        st.session_state.total_tokens = 0
        st.rerun()

    # Build a plain-text transcript for download. We skip the
    # system prompt since it's not part of the visible conversation.
    transcript_lines = [
        f"{m['role'].upper()}: {m['content']}"
        for m in st.session_state.messages
        if m["role"] != "system"
    ]
    transcript = "\n\n".join(transcript_lines) if transcript_lines else "(empty conversation)"

    st.download_button(
        "⬇️ Export chat as .txt",
        data=transcript,
        file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
    )

# ------------------------------------------------------------
# MAIN AREA: render chat history
# ------------------------------------------------------------
st.title("💬 Groq Chat (Streamlit)")
st.caption(f"Model: `{MODEL}` — running on Groq's LPU inference engine")

for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue  # never show the system prompt in the chat bubbles
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------------------------------------------
# Chat input box (pinned to the bottom of the page by Streamlit)
# ------------------------------------------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    # 1) Show + store the user's message immediately.
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2) Call Groq, with a spinner as a lightweight "typing..." indicator.
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                completion = client.chat.completions.create(
                    model=MODEL,
                    messages=st.session_state.messages,  # full history = memory
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                answer = completion.choices[0].message.content

                # Groq's response includes token usage accounting,
                # just like OpenAI's API - useful for cost tracking.
                usage = completion.usage
                tokens_used = usage.total_tokens if usage else 0
                st.session_state.total_tokens += tokens_used

            except Exception as exc:
                answer = f"⚠️ Error calling Groq API: {exc}"
                tokens_used = 0

        st.markdown(answer)
        st.caption(f"🔢 ~{tokens_used} tokens used for this response")

    # 3) Persist the assistant's reply so it survives the next re-run.
    st.session_state.messages.append({"role": "assistant", "content": answer})

# ------------------------------------------------------------
# NOTE: There is no `if __name__ == "__main__"` block here because
# Streamlit apps are launched via the `streamlit run` CLI, which
# imports and executes this script directly - not via `python file.py`.
# ------------------------------------------------------------
