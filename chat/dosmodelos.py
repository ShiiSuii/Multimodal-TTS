import base64
import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox
import threading
import requests
import os

# ================== Config ==================
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"
OLLAMA_URL = "http://localhost:11434/api/generate"

TEXT_MODEL = "llama3"      # LLM para respuestas
VISION_MODEL = "minicpm-v" # LLM visual SOLO para percepción

# Whisper dinámico
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    whisper_size = "small" if free_mem > 2800 else "base" if free_mem > 1500 else "tiny"
else:
    whisper_size = "small"

print(f"📦 Cargando Whisper: {whisper_size} en {device}")
whisper_model = whisper.load_model(whisper_size, device=device)


# ================== Utilidades ==================
def post_ollama(model: str, prompt: str, images_b64=None, stream=False, options=None):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": stream
    }
    if images_b64:
        payload["images"] = images_b64
    if options:
        payload["options"] = options

    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


# ================== Audio I/O ==================
def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    rec = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype=np.int16)
    sd.wait()
    # normalizar evitando división por cero
    maxv = max(1, int(np.max(np.abs(rec))))
    rec = (rec.astype(np.float32) / maxv)
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((rec * 32767).astype(np.int16).tobytes())
    return filename

def transcribe_audio(filename=AUDIO_INPUT):
    result = whisper_model.transcribe(filename, language="es")
    return result.get("text", "").strip()

def speak_with_piper(text: str):
    try:
        cmd = ["piper", "--model", VOICE_MODEL, "--output-file", WAV_FILE]
        subprocess.run(cmd, input=text, text=True, check=False)
        subprocess.run(["aplay", WAV_FILE], check=False)
    except Exception as e:
        chat_print(f"⚠️ Error en TTS Piper: {e}")


# ================== Modelos ==================
def ask_text_llm(prompt: str) -> str:
    try:
        data = post_ollama(
            model=TEXT_MODEL,
            prompt=prompt,
            stream=False,
            options={"temperature": 0.5}
        )
        return data.get("response", "").strip() or "⚠️ Sin respuesta del LLM."
    except Exception as e:
        return f"⚠️ Error consultando {TEXT_MODEL}: {e}"

def perceive_image_minicpm(image_path: str, breve: bool = True) -> str:
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        if breve:
            prompt = "Describe brevemente lo que aparece en la imagen en español, en 1-2 frases."
        else:
            prompt = "Describe con más detalle lo que aparece en la imagen en español."
        data = post_ollama(
            model=VISION_MODEL,
            prompt=prompt,
            images_b64=[b64],
            stream=False,
            options={"temperature": 0.2}
        )
        return data.get("response", "").strip() or "⚠️ Sin respuesta de la percepción."
    except Exception as e:
        return f"⚠️ Error en percepción visual: {e}"


# ================== Cámara ==================
def capture_frame_to(path="frame.jpg", preview_ms=1500):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None, "❌ No se pudo abrir la cámara."
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, "❌ No se pudo capturar un frame."

    cv2.imwrite(path, frame)
    try:
        show = frame.copy()
        cv2.putText(show, "Frame capturado", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Frame para Vision", show)
        cv2.waitKey(preview_ms)
    finally:
        cv2.destroyAllWindows()

    return path, None


# ================== UI Helpers ==================
def chat_print(text: str):
    chat_box.insert(tk.END, text + "\n")
    chat_box.see(tk.END)

def run_async(fn):
    threading.Thread(target=fn, daemon=True).start()


# ================== Acciones UI ==================
def action_send_text():
    prompt = entry.get().strip()
    entry.delete(0, tk.END)
    if not prompt:
        return
    chat_print(f"🙋 Tú: {prompt}")

    def worker():
        # solo texto -> llama3
        resp = ask_text_llm(prompt)
        chat_print(f"🤖 LLM: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp)
    run_async(worker)

def action_speak():
    chat_print("🎤 Grabando 5s...")
    def worker():
        wav = record_audio()
        user_text = transcribe_audio(wav)
        chat_print(f"🗣️ Voz→Texto: {user_text}")
        resp = ask_text_llm(user_text or "Hola")
        chat_print(f"🤖 LLM: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp)
    run_async(worker)

def _get_image_path():
    if cam_var.get():
        path, err = capture_frame_to("frame.jpg", preview_ms=1500)
        if err:
            chat_print(err)
            return None
        return path
    else:
        fp = filedialog.askopenfilename(
            title="Selecciona una imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        return fp or None

def action_vision_only():
    # percepción directa (minicpm-v)
    img = _get_image_path()
    if not img:
        return
    chat_print(f"🖼️ Imagen: {img}")
    def worker():
        desc = perceive_image_minicpm(img, breve=brief_var.get())
        chat_print(f"👁️ Percepción: {desc}\n")
        if tts_var.get():
            speak_with_piper(desc)
    run_async(worker)

def action_vision_fused():
    # percepción (minicpm-v) + redacción (llama3)
    img = _get_image_path()
    if not img:
        return
    chat_print(f"🖼️ Imagen: {img}")
    def worker():
        desc = perceive_image_minicpm(img, breve=brief_var.get())
        chat_print(f"👁️ Percepción: {desc}")
        # pasar la percepción al LLM de texto para respuesta más natural
        style = "breve" if brief_var.get() else "detallada"
        prompt = (f"Percepción visual: {desc}\n"
                  f"Redacta una respuesta natural en español, {style}, evitando redundancias.")
        resp = ask_text_llm(prompt)
        chat_print(f"🧠 Respuesta: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp)
    run_async(worker)


# ================== Tkinter UI ==================
root = tk.Tk()
root.title("Asistente Multimodal (MiniCPM-V + LLM texto)")
root.geometry("820x620")

chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=96, height=28, state="normal")
chat_box.pack(padx=10, pady=10)

bottom = tk.Frame(root)
bottom.pack(fill=tk.X, padx=10)

entry = tk.Entry(bottom, width=50)
entry.pack(side=tk.LEFT, padx=5)

btn_send = tk.Button(bottom, text="Enviar", command=action_send_text)
btn_send.pack(side=tk.LEFT, padx=5)

btn_speak = tk.Button(bottom, text="Hablar 🎤", command=action_speak)
btn_speak.pack(side=tk.LEFT, padx=5)

btn_vision = tk.Button(bottom, text="Visión 🖼️", command=action_vision_only)
btn_vision.pack(side=tk.LEFT, padx=5)

btn_fused = tk.Button(bottom, text="Visión + LLM", command=action_vision_fused)
btn_fused.pack(side=tk.LEFT, padx=5)

# Opciones
opts = tk.Frame(root)
opts.pack(fill=tk.X, padx=10, pady=5)

brief_var = tk.BooleanVar(value=True)
chk_brief = tk.Checkbutton(opts, text="Modo breve", variable=brief_var, onvalue=True, offvalue=False)
chk_brief.pack(side=tk.LEFT, padx=5)

cam_var = tk.BooleanVar(value=True)
chk_cam = tk.Checkbutton(opts, text="Usar cámara (si no, elegir archivo)", variable=cam_var, onvalue=True, offvalue=False)
chk_cam.pack(side=tk.LEFT, padx=5)

tts_var = tk.BooleanVar(value=True)
chk_tts = tk.Checkbutton(opts, text="Leer con Piper", variable=tts_var, onvalue=True, offvalue=False)
chk_tts.pack(side=tk.LEFT, padx=5)

# Hint inicial
chat_print("✅ Listo. Escribe o habla, o usa 'Visión' para percepción con MiniCPM-V.\n"
           " - 'Visión' → descripción directa del modelo visual.\n"
           " - 'Visión + LLM' → percepción visual y luego redacción con LLM de texto.\n"
           "Opciones: 'Modo breve', 'Usar cámara', 'Leer con Piper'.")

root.mainloop()
