import os
import tempfile
import streamlit as st
import requests
from gtts import gTTS
import speech_recognition as sr
from dotenv import load_dotenv
load_dotenv()

# -----------------------
# CONFIG
# -----------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # set this in Streamlit Cloud secrets
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are Yash Gore.
Answer succinctly in a friendly and professional tone.
When asked behavioral questions, prefer concise real examples.
Keep answers short (1-3 sentences) unless asked to elaborate.
"""

# Persona answers (editable)
PROFILE = {
    "life_story": "I grew up curious about how software can solve real problems; I built projects like RAG Document QnA pipelines and a healthcare app using Firebase, and now I focus on full-stack and AI agent systems.",
    "superpower": "Learning quickly and applying new ML/AI tools to practical projects.",
    "growth_areas": "1) Product-minded systems design; 2) Large-scale distributed systems; 3) Prompt engineering & agent orchestration.",
    "coworker_misconception": "People sometimes assume I'm quiet — I'm actually deliberate and like to think before I speak.",
    "pushing_limits": "I set small time-bound experiments and deploy minimal prototypes; then iterate fast based on results."
}

# -----------------------
# HELPERS
# -----------------------
def transcribe_audio(file_path: str) -> str:
    """Convert speech to text using free SpeechRecognition + Google Web Speech."""
    r = sr.Recognizer()
    with sr.AudioFile(file_path) as source:
        audio = r.record(source)
    try:
        return r.recognize_google(audio)
    except sr.UnknownValueError:
        return ""
    except Exception as e:
        return f"Error: {e}"

def query_groq(user_input: str) -> str:
    """Send user input to Groq LLM."""
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input}
        ],
        "temperature": 0.2,
        "max_tokens": 400
    }
    resp = requests.post(GROQ_URL, headers=headers, json=payload)
    if resp.status_code != 200:
        return f"LLM Error: {resp.text}"
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()

def text_to_speech(text: str) -> str:
    """Convert text to audio and return file path."""
    tmp = tempfile.gettempdir()
    file_path = os.path.join(tmp, "reply.mp3")
    tts = gTTS(text=text, lang="en")
    tts.save(file_path)
    return file_path

# -----------------------
# STREAMLIT UI
# -----------------------
st.set_page_config(page_title="Voice Interview Bot - Yash Gore", page_icon="🎤")

st.title("🎤 Voice Interview Bot — Yash Gore")
st.markdown("Ask me interview-style questions by **voice** or **text**. I’ll respond as myself (Yash).")

# Input options
tab1, tab2 = st.tabs(["🎙️ Voice Input", "⌨️ Text Input"])

with tab1:
    st.info("Upload a short audio question (WAV/MP3).")
    audio_file = st.file_uploader("Upload your voice question", type=["wav", "mp3", "m4a"])
    if audio_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_file.read())
            tmp_path = tmp_file.name

        transcript = transcribe_audio(tmp_path)
        st.write("**Transcript:**", transcript)

        if transcript:
            reply = query_groq(transcript)
            st.write("**Bot Reply:**", reply)

            audio_out = text_to_speech(reply)
            st.audio(audio_out)

with tab2:
    user_input = st.text_area("Type your question:", placeholder="e.g. What's your #1 superpower?")
    if st.button("Ask"):
        if user_input.strip() != "":
            reply = query_groq(user_input)
            st.write("**Bot Reply:**", reply)

            audio_out = text_to_speech(reply)
            st.audio(audio_out)
