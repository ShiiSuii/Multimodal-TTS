import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
import tkinter as tk
from tkinter import scrolledtext
import threading
import requests, base64

# Configuración
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"

# Whisper dinámico
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    whisper_size = "small" if free_mem > 2800 else "base" if free_mem > 1500 else "tiny"
else:
    whisper_size = "base"

print(f"📦 Cargando Whisper: {whisper_size} en {device}")
whisper_model = whisper.load_model(whisper_size, device=device)

# === Funciones ===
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

def capture_frame(show_window=True):
    """Captura un frame de la cámara y opcionalmente lo muestra"""
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None

    img_path = "frame.jpg"
    cv2.imwrite(img_path, frame)

    if show_window:
        preview = frame.copy()
        cv2.putText(preview, "Frame capturado", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Imagen enviada a MiniCPM-V", preview)
        cv2.waitKey(2000)  # mostrar 2 segundos
        cv2.destroyAllWindows()

    return img_path

def vision_with_minicpm(img_path, prompt="Describe en detalle lo que ves en la imagen."):
    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    payload = {
        "model": "minicpm-v",
        "prompt": prompt,
        "images": [img_b64],
        "stream": False
    }

    resp = requests.post("http://localhost:11434/api/generate", json=payload)
    data = resp.json()
    return data.get("response", "❌ No se obtuvo respuesta del modelo.")

def ask_ollama(prompt: str, model: str = "llama3") -> str:
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

def speak_with_piper(text: str):
    cmd = ["piper", "--model", VOICE_MODEL, "--output-file", WAV_FILE]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", WAV_FILE])

def process_input(pregunta):
    if "ves" in pregunta.lower() or "imagen" in pregunta.lower() or "foto" in pregunta.lower():
        img_path = capture_frame(show_window=True)
        if img_path:
            respuesta = vision_with_minicpm(img_path, prompt=f"El usuario pregunta: '{pregunta}'. Responde en español.")
        else:
            respuesta = "❌ No se pudo acceder a la cámara."
    else:
        respuesta = ask_ollama(pregunta)
    return respuesta

# === Tkinter UI ===
def send_message():
    pregunta = entry.get()
    entry.delete(0, tk.END)
    if not pregunta.strip():
        return
    chat_box.insert(tk.END, f"🙋 Tú: {pregunta}\n")
    respuesta = process_input(pregunta)
    chat_box.insert(tk.END, f"🤖 LLM: {respuesta}\n\n")
    chat_box.see(tk.END)
    speak_with_piper(respuesta)

def voice_input():
    filename = record_audio()
    pregunta = transcribe_audio(filename)
    chat_box.insert(tk.END, f"🎤 Tú (voz): {pregunta}\n")
    respuesta = process_input(pregunta)
    chat_box.insert(tk.END, f"🤖 LLM: {respuesta}\n\n")
    chat_box.see(tk.END)
    speak_with_piper(respuesta)

def run_async(func):
    threading.Thread(target=func).start()

# Ventana principal
root = tk.Tk()
root.title("Asistente Multimodal con MiniCPM-V")

chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=70, height=25, state="normal")
chat_box.pack(padx=10, pady=10)

entry = tk.Entry(root, width=50)
entry.pack(side=tk.LEFT, padx=10, pady=5)

send_button = tk.Button(root, text="Enviar", command=lambda: run_async(send_message))
send_button.pack(side=tk.LEFT)

voice_button = tk.Button(root, text="Hablar 🎤", command=lambda: run_async(voice_input))
voice_button.pack(side=tk.LEFT)

root.mainloop()
