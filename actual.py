import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
import base64
import requests
import tkinter as tk
from tkinter import scrolledtext, filedialog
import threading

# ================= Configuración =================
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"
OLLAMA_API = "http://localhost:11434/api/generate"

# Whisper dinámico
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    whisper_size = "small" if free_mem > 2800 else "base" if free_mem > 1500 else "tiny"
else:
    whisper_size = "small"

print(f"📦 Cargando Whisper: {whisper_size} en {device}")
whisper_model = whisper.load_model(whisper_size, device=device)

# ================= Funciones de audio =================
def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype=np.int16)
    sd.wait()
    recording = recording / np.max(np.abs(recording))
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((recording * 32767).astype(np.int16).tobytes())
    return filename

def transcribe_audio(filename=AUDIO_INPUT):
    result = whisper_model.transcribe(filename, language="es")
    return result["text"].strip()

def speak_with_piper(text: str):
    cmd = ["piper", "--model", VOICE_MODEL, "--output-file", WAV_FILE]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", WAV_FILE])

# ================= Funciones LLM =================
def ask_ollama(prompt: str, model: str = "llama3") -> str:
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

# ================= Función visión con MiniCPM-V =================
def vision_with_minicpm(img_path, modo_breve=True):
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    if modo_breve:
        prompt = "Describe brevemente lo que aparece en la imagen en español."
    else:
        prompt = "Describe con mucho detalle lo que aparece en la imagen en español."

    payload = {
        "model": "minicpm-v",
        "prompt": prompt,
        "images": [img_b64],
        "stream": False
    }

    resp = requests.post(OLLAMA_API, json=payload)
    data = resp.json()
    return data.get("response", "❌ No se obtuvo respuesta del modelo.")

# ================= Tkinter UI =================
def send_message():
    pregunta = entry.get()
    entry.delete(0, tk.END)
    if not pregunta.strip():
        return
    chat_box.insert(tk.END, f"🙋 Tú: {pregunta}\n")
    respuesta = ask_ollama(pregunta)
    chat_box.insert(tk.END, f"🤖 LLM: {respuesta}\n\n")
    chat_box.see(tk.END)
    speak_with_piper(respuesta)

def voice_input():
    filename = record_audio()
    pregunta = transcribe_audio(filename)
    chat_box.insert(tk.END, f"🎤 Tú (voz): {pregunta}\n")
    respuesta = ask_ollama(pregunta)
    chat_box.insert(tk.END, f"🤖 LLM: {respuesta}\n\n")
    chat_box.see(tk.END)
    speak_with_piper(respuesta)

def vision_input():
    filepath = filedialog.askopenfilename(title="Selecciona una imagen")
    if not filepath:
        return
    chat_box.insert(tk.END, f"🖼️ Imagen seleccionada: {filepath}\n")
    respuesta = vision_with_minicpm(filepath, modo_breve=modo_breve.get())
    chat_box.insert(tk.END, f"🤖 Visión: {respuesta}\n\n")
    chat_box.see(tk.END)
    speak_with_piper(respuesta)

def run_async(func):
    threading.Thread(target=func).start()

# Ventana principal
root = tk.Tk()
root.title("Asistente Multimodal")

chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=70, height=25, state="normal")
chat_box.pack(padx=10, pady=10)

entry = tk.Entry(root, width=50)
entry.pack(side=tk.LEFT, padx=10, pady=5)

send_button = tk.Button(root, text="Enviar", command=lambda: run_async(send_message))
send_button.pack(side=tk.LEFT)

voice_button = tk.Button(root, text="Hablar 🎤", command=lambda: run_async(voice_input))
voice_button.pack(side=tk.LEFT)

vision_button = tk.Button(root, text="Visión 🖼️", command=lambda: run_async(vision_input))
vision_button.pack(side=tk.LEFT)

# Toggle breve/detallado
modo_breve = tk.BooleanVar(value=True)
toggle_button = tk.Checkbutton(root, text="Modo breve", variable=modo_breve, onvalue=True, offvalue=False)
toggle_button.pack(side=tk.LEFT, padx=10)

root.mainloop()
