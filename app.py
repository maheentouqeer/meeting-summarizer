import gradio as gr
import tempfile
import os
from gtts import gTTS
from faster_whisper import WhisperModel
import requests
import json

# === CONFIG ===
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
TOGETHER_MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"

# === Load Whisper Model Once ===
print("[INIT] Loading Whisper model once at startup...")
whisper_model = WhisperModel("base", compute_type="int8")  # You can also try "tiny" for faster results

# === STEP 1: Transcribe Audio with Faster-Whisper ===
def transcribe_audio(audio_path):
    print("[INFO] Transcribing audio...")
    segments, _ = whisper_model.transcribe(audio_path)
    transcription = " ".join([segment.text for segment in segments])
    return transcription

# === STEP 2: Summarize with Together.ai ===
def summarize_text(text):
    print("[INFO] Calling Together.ai to summarize...")
    endpoint = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }

    messages = [
        {"role": "system", "content": "You are a helpful assistant that summarizes meeting transcripts."},
        {"role": "user", "content": f"Summarize the following meeting transcript in concise bullet points:\n\n{text}"}
    ]

    payload = {
        "model": TOGETHER_MODEL,
        "messages": messages,
        "max_tokens": 500,
        "temperature": 0.5
    }

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        return f"[ERROR] API error: {str(e)}"
    except KeyError:
        return "[ERROR] Unexpected API response structure."

# === STEP 3: Text to Speech ===
def speak_summary(summary_text):
    print("[INFO] Generating speech...")
    tts = gTTS(summary_text)
    tts_path = tempfile.mktemp(suffix=".mp3")
    tts.save(tts_path)
    return tts_path

# === MAIN WORKFLOW ===
def process_meeting(audio):
    if not audio:
        return "No audio provided", "", None
    transcription = transcribe_audio(audio)
    summary = summarize_text(transcription)
    spoken_summary_path = speak_summary(summary)
    return transcription, summary, spoken_summary_path

# === GRADIO UI ===
with gr.Blocks() as demo:
    gr.Markdown("## 💻 Meeting Summarizer — STT + LLM + TTS")

    audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="🎙 Upload or Record Meeting Audio")
    transcribed_output = gr.Textbox(label="📝 Transcription")
    summary_output = gr.Textbox(label="📌 Summary")
    spoken_output = gr.Audio(label="🔊 Listen to Summary", type="filepath")

    summarize_btn = gr.Button("🚀 Generate Summary")
    summarize_btn.click(fn=process_meeting, inputs=[audio_input],
                        outputs=[transcribed_output, summary_output, spoken_output])

demo.launch()
