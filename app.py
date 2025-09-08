# app.py
import os
import re
import json
import streamlit as st
import fitz  # PyMuPDF
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load Hugging Face token from .env
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN", "")
if not HF_TOKEN:
    st.error("Set HF_TOKEN in .env (your Hugging Face API token).")
    st.stop()

# Model ID (chat model)
MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"

# Create client
client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

st.title("📄 Resume Reviewer — Hugging Face Chat API")

# --- Resume Upload / Textbox ---
uploaded = st.file_uploader("Upload resume PDF (or leave blank to paste)", type=["pdf"])
resume_text = ""
if uploaded:
    pdf_bytes = uploaded.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    resume_text = "\n".join([p.get_text() for p in doc])
else:
    resume_text = st.text_area("Or paste your resume text here", height=300)

job_role = st.text_input("Target job role (e.g., Data Scientist)")
job_desc = st.text_area("Optional: paste the job description (helps tailoring)", height=200)


# --- Prompt Builder ---
def build_prompt_json(resume_text: str, job_role: str, job_desc: str):
    schema = {
        "sections": {
            "Header": {"good": "", "improvements": []},
            "Summary": {"good": "", "improvements": []},
            "Experience": {"good": "", "improvements": []},
            "Education": {"good": "", "improvements": []},
            "Skills": {"good": "", "improvements": []},
            "Formatting": {"good": "", "improvements": []}
        },
        "score": 0,
        "missing_keywords": [],
        "summary_rewrite": ""
    }
    return (
        "You are an expert resume reviewer. "
        "Return ONLY valid JSON matching the schema exactly below. "
        "Do not output extra commentary.\n\n"
        f"Resume:\n{resume_text[:8000]}\n\n"
        f"Target job role: {job_role}\n"
        f"Job description:\n{job_desc[:8000]}\n\n"
        f"Schema:\n{json.dumps(schema)}\n\n"
        "Rules: score 0–100, missing_keywords = list of strings, summary_rewrite = 1 paragraph."
    )


# --- Safe JSON extractor ---
def extract_json_from_text(s: str):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{(?:.|\n)*\})", s)
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except Exception:
            return None


# --- Hugging Face Chat Call ---
@st.cache_data(show_spinner=False, ttl=3600)
def call_hf_chat(prompt: str, max_new_tokens: int = 700):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    out = client.chat_completion(messages=messages, max_tokens=max_new_tokens)
    return out.choices[0].message["content"]


# --- Streamlit button ---
if st.button("Review resume"):
    if not resume_text.strip() or not job_role.strip():
        st.warning("Please provide resume text (or upload) and a target job role.")
    else:
        with st.spinner("Calling Hugging Face Chat API..."):
            prompt = build_prompt_json(resume_text, job_role, job_desc)
            raw = call_hf_chat(prompt)
            parsed = extract_json_from_text(raw)
            if not parsed:
                st.error("Model did not return valid JSON. Raw output shown below.")
                st.code(raw)
            else:
                st.success(f"Score: {parsed.get('score', 'N/A')}")
                st.subheader("Missing keywords")
                st.write(parsed.get("missing_keywords", []))
                st.subheader("Sectioned feedback")
                for sec, val in parsed["sections"].items():
                    st.markdown(f"**{sec}**")
                    st.write("Good:", val.get("good", ""))
                    st.write("Improvements:")
                    for i, it in enumerate(val.get("improvements", []), 1):
                        st.write(f"{i}. {it}")
                st.subheader("Summary Rewrite")
                st.write(parsed.get("summary_rewrite", ""))
