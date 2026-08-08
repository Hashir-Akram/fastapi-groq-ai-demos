"""
demo15_ai_copilot.py
============================================================
WHAT THIS DEMO TEACHES
------------------------------------------------------------
How to build a GitHub-Copilot-style coding assistant with 4
distinct, focused tools (Explain / Fix / Generate / Review),
each using a carefully crafted prompt for that specific job.

WHY 4 SEPARATE TOOLS INSTEAD OF ONE GENERIC "ASK" BOX?
------------------------------------------------------------
Real AI coding tools rarely expose one generic chat box for
everything. Instead they offer FOCUSED actions, each with its
own prompt engineered for that exact task:
  - "Explain" wants a clear, structured walkthrough
  - "Fix Bug" wants a diagnosis + corrected code
  - "Generate" wants runnable code with minimal commentary
  - "Review" wants critical, structured feedback

Splitting these into separate prompts/tools produces MUCH higher
quality, more predictable output than one catch-all prompt - a
core lesson in practical prompt engineering.

CONCEPT DEMONSTRATED
------------------------------------------------------------
- 4 tabs, each calling Groq with a task-specific system prompt
- st.code(language="python") for syntax-highlighted output
- Low temperature (0.1) for all 4 tools, since code tasks need
  correctness/consistency over creativity
- A "copy" affordance via st.code's built-in copy-to-clipboard icon

HOW TO RUN
------------------------------------------------------------
    streamlit run demo15_ai_copilot.py

WHAT TO OBSERVE
------------------------------------------------------------
- Tab 1: paste any function -> get a plain-English walkthrough.
- Tab 2: paste broken code + the error message -> get a diagnosis
  and a corrected version, with the fix explained.
- Tab 3: describe a task in English -> get runnable Python code.
- Tab 4: paste code -> get a structured review (bugs, security,
  style) rather than free-form prose.
============================================================
"""

import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="Module 7 - AI Code Copilot", page_icon="🧑‍💻", layout="wide")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


client = get_client()


def call_groq(system_prompt: str, user_prompt: str, max_tokens: int = 1500) -> str:
    """
    Shared helper used by all 4 tools. temperature=0.1 everywhere
    because code tasks (explain/fix/generate/review) benefit from
    consistency and correctness far more than creative variety.
    """
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return completion.choices[0].message.content
    except Exception as exc:
        return f"⚠️ Error calling Groq API: {exc}"


st.title("🧑‍💻 AI Code Copilot")
st.caption(f"Model: `{MODEL}` · temperature=0.1 for all tools (code needs correctness, not creativity)")

tab1, tab2, tab3, tab4 = st.tabs(["📖 Explain Code", "🐛 Fix Bug", "✨ Generate Code", "🔍 Review Code"])

# ============================================================
# TAB 1 - Explain Code
# ============================================================
with tab1:
    st.subheader("Explain Code")
    st.caption("Paste any code snippet to get a plain-English, step-by-step explanation.")

    explain_code_input = st.text_area("Paste your code", height=250, key="explain_input")

    if st.button("Explain", key="explain_btn", type="primary"):
        if not explain_code_input.strip():
            st.warning("Please paste some code first.")
        else:
            with st.spinner("Analysing code..."):
                explanation = call_groq(
                    system_prompt=(
                        "You are an expert programming teacher. Explain code clearly, "
                        "step by step, for someone learning to program. Mention what "
                        "each key part does and why."
                    ),
                    user_prompt=f"Explain this code:\n\n```\n{explain_code_input}\n```",
                )
            st.markdown("### Explanation")
            st.markdown(explanation)

# ============================================================
# TAB 2 - Fix Bug
# ============================================================
with tab2:
    st.subheader("Fix Bug")
    st.caption("Paste broken code AND the error message you're seeing.")

    col1, col2 = st.columns(2)
    with col1:
        buggy_code = st.text_area("Broken code", height=250, key="fix_code_input")
    with col2:
        error_message = st.text_area("Error message / traceback", height=250, key="fix_error_input")

    if st.button("Fix It", key="fix_btn", type="primary"):
        if not buggy_code.strip():
            st.warning("Please paste some code first.")
        else:
            with st.spinner("Diagnosing and fixing..."):
                fix_result = call_groq(
                    system_prompt=(
                        "You are a senior debugging expert. Given broken code and an "
                        "optional error message, (1) briefly diagnose the root cause, "
                        "then (2) provide the FULL corrected code in a code block."
                    ),
                    user_prompt=(
                        f"Broken code:\n```\n{buggy_code}\n```\n\n"
                        f"Error message:\n{error_message or '(none provided)'}"
                    ),
                )
            st.markdown("### Diagnosis & Fix")
            st.markdown(fix_result)

# ============================================================
# TAB 3 - Generate Code
# ============================================================
with tab3:
    st.subheader("Generate Code")
    st.caption("Describe what you want in plain English, get runnable Python code back.")

    generate_description = st.text_area(
        "Describe what you want",
        height=150,
        placeholder="e.g. A function that reads a CSV and returns the top 5 rows by a given column.",
        key="generate_input",
    )

    if st.button("Generate", key="generate_btn", type="primary"):
        if not generate_description.strip():
            st.warning("Please describe what you want first.")
        else:
            with st.spinner("Generating code..."):
                generated = call_groq(
                    system_prompt=(
                        "You are an expert Python developer. Generate clean, correct, "
                        "well-commented Python code for the user's request. Return ONLY "
                        "the code in a single code block, with a one-line explanation above it."
                    ),
                    user_prompt=generate_description,
                    max_tokens=2000,  # code generation needs more headroom than other tools
                )
            st.markdown("### Generated Code")
            st.markdown(generated)
            # Also render just the description as a highlighted code block for easy copying,
            # in case the model's raw markdown code fences render oddly.
            st.caption("👆 Use the copy icon in the top-right of any code block above to copy it.")

# ============================================================
# TAB 4 - Review Code
# ============================================================
with tab4:
    st.subheader("Review Code")
    st.caption("Paste code to get a structured quality + security review.")

    review_code_input = st.text_area("Paste code to review", height=250, key="review_input")

    if st.button("Review", key="review_btn", type="primary"):
        if not review_code_input.strip():
            st.warning("Please paste some code first.")
        else:
            with st.spinner("Reviewing code..."):
                review = call_groq(
                    system_prompt=(
                        "You are a senior code reviewer performing a quality and security "
                        "review. Structure your response with these exact headings: "
                        "'## Bugs', '## Security Concerns', '## Style & Best Practices', "
                        "'## Overall Verdict'. Under each heading, use bullet points. If a "
                        "section has nothing to report, write 'None found.' under it."
                    ),
                    user_prompt=f"Review this code:\n\n```\n{review_code_input}\n```",
                )
            st.markdown("### Review")
            st.markdown(review)
            st.code(review_code_input, language="python")
