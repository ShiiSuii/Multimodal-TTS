import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
from ultralytics import YOLO
import tkinter as tk
from tkinter import scrolledtext, ttk
from PIL import Image, ImageTk
import threading

# ================= Configuración =================
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"

# Whisper dinámico
device = "cuda" if torch.cuda.is_available() else "cpu"
whisper_size = "base"
print(f"📦 Cargando Whisper: {whisper_size} en {device}")
whisper_model = whisper.load_model(whisper_size, device=device)

# YOLO por defecto
yolo_model = YOLO("yolov8x.pt")

# ================= Audio =================
def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate,
                       channels=1, dtype=np.int16)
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

# ================= YOLO =================
def detect_objects_once():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None, ["❌ No se pudo abrir la cámara."]

    results = yolo_model(frame, verbose=False)
    detected_labels = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = r.names[cls]
            detected_labels.append(label)

            # Dibujar
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame, detected_labels if detected_labels else ["Nada claro"]

# ================= LLM =================
def ask_ollama(prompt: str, model: str = "llama3") -> str:
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

# ================= TTS =================
def speak_with_piper(text: str):
    cmd = ["piper", "--model", VOICE_MODEL, "--output-file", WAV_FILE]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", WAV_FILE])

# ================= Lógica =================
def process_input(pregunta):
    if "ves" in pregunta.lower():
        frame, labels = detect_objects_once()
        if frame is not None:
            show_frame(frame)
        descripcion = f"Detecté: {', '.join(set(labels))}"
        respuesta = ask_ollama(
            f"La cámara detecta: {descripcion}. Responde en español de forma natural."
        )
    else:
        respuesta = ask_ollama(pregunta)
    return respuesta

# ================= Tkinter UI =================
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

# ================= Mostrar frame en Tkinter =================
def show_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.config(image=imgtk)
    video_label.image = imgtk

# ================= Cambiar modelo YOLO =================
def change_model(event=None):
    global yolo_model
    selected = model_var.get()
    chat_box.insert(tk.END, f"📦 Cargando modelo YOLO: {selected}\n")
    chat_box.see(tk.END)
    yolo_model = YOLO(selected)

# ================= UI principal =================
root = tk.Tk()
root.title("Asistente Multimodal con YOLO")

chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=60, height=15, state="normal")
chat_box.pack(padx=10, pady=10)

entry = tk.Entry(root, width=50)
entry.pack(side=tk.LEFT, padx=10, pady=5)

send_button = tk.Button(root, text="Enviar", command=lambda: run_async(send_message))
send_button.pack(side=tk.LEFT)

voice_button = tk.Button(root, text="Hablar 🎤", command=lambda: run_async(voice_input))
voice_button.pack(side=tk.LEFT)

# Selector de modelos YOLO
model_var = tk.StringVar(value="yolov8n.pt")
model_selector = ttk.Combobox(root, textvariable=model_var,
                              values=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
                              state="readonly", width=15)
model_selector.pack(padx=10, pady=5)
model_selector.bind("<<ComboboxSelected>>", change_model)

video_label = tk.Label(root)  # aquí se mostrará YOLO
video_label.pack(padx=10, pady=10)

root.mainloop()
