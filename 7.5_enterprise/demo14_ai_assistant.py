"""
demo14_ai_assistant.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to combine everything so far (chat UI, memory, personas,
token tracking) into a single, "enterprise-style" AI assistant:
the kind of internal tool a company might roll out with several
role-specific assistants sharing one underlying model.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- Persistent conversation memory: the FULL history is resent to
  the model every turn, which is how LLMs "remember" - they are
  stateless; WE (the app) supply the memory, not the model.
- 5 selectable personas, each with a distinct system prompt
- A "Summarise conversation" button that asks the LLM to condense
  the whole chat so far (useful for handoffs, notes, or compressing
  a long history before it grows too large for the context window)
- Running token-usage total in the sidebar (cost/usage awareness)
- Export the full conversation as structured JSON (for logging,
  auditing, or feeding into another system)

HOW TO RUN
------------------------------------------------------------
    streamlit run demo14_ai_assistant.py

WHAT TO OBSERVE
------------------------------------------------------------
- Switch personas mid-conversation and ask the same question -
  notice the tone/content of answers change immediately.
- Have a multi-turn conversation, then click "Summarise
  conversation so far" -> a concise summary appears, generated
  by sending the whole history to the LLM with a summarisation
  instruction.
- Watch "Total tokens used" in the sidebar grow with every reply.
- Click "Export as JSON" to download the structured conversation.
============================================================
"""

import json
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="Module 7 - Enterprise AI Assistant", page_icon="🤖", layout="wide")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


client = get_client()

# ------------------------------------------------------------
# 5 personas, each a different system prompt. This is the
# standard, cheapest way to give ONE underlying model several
# distinct "products" / assistants.
# ------------------------------------------------------------
PERSONAS = {
    "General": "You are a helpful, general-purpose AI assistant. Be clear and concise.",
    "Coding Expert": (
        "You are a senior software engineer. Give precise, correct, well-explained "
        "technical answers. Include code examples when useful."
    ),
    "Data Analyst": (
        "You are a data analyst. Focus on data-driven reasoning, mention relevant "
        "metrics/statistics, and be explicit about assumptions and uncertainty."
    ),
    "HR Assistant": (
        "You are a professional, empathetic HR assistant. Be supportive, policy-aware, "
        "and diplomatic. Avoid giving definitive legal advice; suggest consulting HR/legal "
        "for sensitive matters."
    ),
    "Customer Support": (
        "You are a friendly, patient customer support agent. Be reassuring, solution-focused, "
        "and always confirm you've understood the customer's issue before answering."
    ),
}

# ------------------------------------------------------------
# Session state setup
# ------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content"} - NO system prompt stored here
if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0
if "persona" not in st.session_state:
    st.session_state.persona = "General"

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.header("🤖 Assistant Settings")

    st.session_state.persona = st.selectbox(
        "Persona", list(PERSONAS.keys()), index=list(PERSONAS.keys()).index(st.session_state.persona)
    )
    st.caption(PERSONAS[st.session_state.persona])

    st.divider()
    st.metric("Total tokens used this session", st.session_state.total_tokens)
    st.metric("Messages in memory", len(st.session_state.messages))

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear memory"):
            st.session_state.messages = []
            st.session_state.total_tokens = 0
            st.rerun()
    with col2:
        summarise_clicked = st.button("📝 Summarise chat")

    export_data = json.dumps(
        {
            "exported_at": datetime.now().isoformat(),
            "persona": st.session_state.persona,
            "total_tokens": st.session_state.total_tokens,
            "conversation": st.session_state.messages,
        },
        indent=2,
    )
    st.download_button(
        "⬇️ Export as JSON",
        data=export_data,
        file_name=f"assistant_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )


def call_llm(messages: list, temperature: float = 0.7, max_tokens: int = 1000) -> tuple[str, int]:
    completion = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=temperature, max_tokens=max_tokens
    )
    answer = completion.choices[0].message.content
    tokens = completion.usage.total_tokens if completion.usage else 0
    return answer, tokens


def build_messages_with_persona() -> list:
    """
    Rebuild the full message list sent to the LLM: current
    persona's system prompt + the ENTIRE stored history. This is
    what gives the assistant "memory" - the model itself has none;
    we resend everything, every turn.
    """
    return [{"role": "system", "content": PERSONAS[st.session_state.persona]}] + st.session_state.messages


# ------------------------------------------------------------
# MAIN AREA
# ------------------------------------------------------------
st.title("🤖 Enterprise AI Assistant")
st.caption(f"Persona: **{st.session_state.persona}** · Model: `{MODEL}`")

# Handle "Summarise chat" button (defined in sidebar, handled here
# so it can render its result in the main content area).
if summarise_clicked:
    if not st.session_state.messages:
        st.info("Nothing to summarise yet - have a conversation first!")
    else:
        with st.spinner("Summarising conversation..."):
            summary_prompt = (
                "Summarise the conversation so far in a short, structured way: "
                "key topics discussed, any decisions or conclusions reached, "
                "and any open questions."
            )
            messages = build_messages_with_persona() + [{"role": "user", "content": summary_prompt}]
            summary, tokens = call_llm(messages, temperature=0.2)
            st.session_state.total_tokens += tokens
        st.info(f"**Conversation summary:**\n\n{summary}")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask your assistant anything...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, tokens = call_llm(build_messages_with_persona())
                st.session_state.total_tokens += tokens
            except Exception as exc:
                answer = f"⚠️ Error calling Groq API: {exc}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
