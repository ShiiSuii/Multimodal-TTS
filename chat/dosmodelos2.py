import base64
import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
import tkinter as tk
from tkinter import scrolledtext, filedialog
import threading
import requests
import os
import uuid

# ====== (Opcional) Reducción de ruido si está instalada ======
try:
    import noisereduce as nr
    HAS_NR = True
except Exception:
    HAS_NR = False

# ================== Config ==================
VOICE_MODELS = {
    "es_male": "/home/pablo/Sistema/llm/es_ES-davefx-medium.onnx",
    "en_female": os.path.expanduser("~/.local/share/piper/voices/en_US/en_US-amy-medium.onnx"),
    "en_male": os.path.expanduser("~/.local/share/piper/voices/en_US/ryan/medium/en_US-ryan-medium.onnx")
}

AUDIO_INPUT = "input.wav"
OLLAMA_URL = "http://localhost:11434/api/generate"

TEXT_MODEL = "llama3"       # LLM para respuestas
VISION_MODEL = "minicpm-v"  # LLM visual SOLO para percepción

# ================== Whisper ==================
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
    payload = {"model": model, "prompt": prompt, "stream": stream}
    if images_b64:
        payload["images"] = images_b64
    if options:
        payload["options"] = options

    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()

def energy_vad_trim(x: np.ndarray, sr: int, thresh: float = 0.02, win: int = 1024):
    """Recorta silencios al inicio/fin según energía."""
    x = x.squeeze()
    if x.ndim != 1:
        x = x.reshape(-1)
    # Envolvente por media móvil de |x|
    env = np.convolve(np.abs(x), np.ones(win) / win, mode='same')
    idx = np.where(env > thresh)[0]
    if idx.size == 0:
        return x  # todo silencio, devolvemos igual
    start = max(idx[0] - win, 0)
    end = min(idx[-1] + win, len(x) - 1)
    return x[start:end+1]

def ui_lang_code():
    """Devuelve 'es' o 'en' según la voz elegida en la UI."""
    key = get_selected_voice()
    return "en" if key.startswith("en_") else "es"

# ================== Audio I/O ==================
def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    # Grabamos en float32 [-1,1]
    rec = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()

    # (Opcional) Reducción de ruido
    if HAS_NR:
        rec = nr.reduce_noise(y=rec.squeeze(), sr=samplerate).reshape(-1, 1)

    # Recorte de silencios (VAD sencillo por energía)
    rec = energy_vad_trim(rec, samplerate, thresh=0.02, win=1024).reshape(-1, 1)

    # Normalización segura
    peak = float(np.max(np.abs(rec)) + 1e-6)
    rec = rec / peak

    # Guardar como PCM16
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((rec * 32767).astype(np.int16).tobytes())
    return filename

def transcribe_audio(filename=AUDIO_INPUT):
    """
    Detección automática de idioma para mejorar precisión.
    fp16 según dispositivo.
    """
    result = whisper_model.transcribe(
        filename,
        language=None,            # autodetección
        fp16=(device == "cuda"),
        condition_on_previous_text=False,
        temperature=0.0,          # más estable
        no_speech_threshold=0.6,  # ignora silencios
        logprob_threshold=-1.0,   # evita aceptar basura con baja confianza
        compression_ratio_threshold=2.4
    )
    return result.get("text", "").strip()

def speak_with_piper(text: str, voice_key: str = "es_male"):
    """Lee el texto con Piper usando la voz seleccionada por clave VOICE_MODELS."""
    try:
        voice_path = VOICE_MODELS.get(voice_key, VOICE_MODELS["es_male"])
        if not os.path.exists(voice_path):
            chat_print(f"⚠️ Modelo de voz no encontrado: {voice_path}")
            return
        unique_name = f"respuesta_{uuid.uuid4().hex[:8]}.wav"
        cmd = ["piper", "--model", voice_path, "--output-file", unique_name]
        subprocess.run(cmd, input=text, text=True, check=False)
        subprocess.run(["aplay", unique_name], check=False)
        os.remove(unique_name)
    except Exception as e:
        chat_print(f"⚠️ Error en TTS Piper: {e}")

# ================== Modelos ==================
def ask_text_llm(prompt: str, force_lang: str = None) -> str:
    """
    Envía prompt al LLM, forzando idioma de salida coherente con la voz elegida.
    force_lang: 'es' | 'en' | None
    """
    try:
        lang = force_lang or ui_lang_code()
        if lang == "en":
            prefix = "Please reply in natural, concise English."
        else:
            prefix = "Responde en español con naturalidad y claridad."
        final_prompt = f"{prefix}\n\n{prompt}"

        data = post_ollama(
            model=TEXT_MODEL,
            prompt=final_prompt,
            stream=False,
            options={"temperature": 0.4}
        )
        return data.get("response", "").strip() or "⚠️ Sin respuesta del LLM."
    except Exception as e:
        return f"⚠️ Error consultando {TEXT_MODEL}: {e}"

def perceive_image_minicpm(image_path: str, breve: bool = True, lang: str = None) -> str:
    """
    Pide la descripción de la imagen en el idioma seleccionado (es/en).
    """
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        lang = lang or ui_lang_code()
        if lang == "en":
            prompt = ("Briefly describe what is in the image in English."
                      if breve else
                      "Describe in more detail what is in the image in English.")
        else:
            prompt = ("Describe brevemente lo que aparece en la imagen en español."
                      if breve else
                      "Describe con más detalle lo que aparece en la imagen en español.")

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

def perceive_and_reply(img_path: str, breve: bool = True):
    # Idioma según voz elegida en UI
    lang = ui_lang_code()

    # Paso 1: percepción en el idioma elegido
    desc = perceive_image_minicpm(img_path, breve=breve, lang=lang)
    chat_print(f"👁️ Percepción: {desc}")

    # Paso 2: redacción natural en el mismo idioma
    if lang == "en":
        if breve:
            prompt = (
                f"Visual perception: {desc}\n\n"
                "Reply in natural English, like a short chat. Max 1–2 clear sentences."
            )
        else:
            prompt = (
                f"Visual perception: {desc}\n\n"
                "Reply in English with a bit more detail (one short paragraph), natural and focused."
            )
    else:
        if breve:
            prompt = (
                f"Percepción visual: {desc}\n\n"
                "Responde en español con naturalidad, como en una charla. "
                "Máximo 1–2 frases, claras y directas."
            )
        else:
            prompt = (
                f"Percepción visual: {desc}\n\n"
                "Responde en español con más detalle, pero sin exceder un párrafo. "
                "Debe sonar natural y centrado."
            )

    resp = ask_text_llm(prompt, force_lang=lang)
    return resp.strip() or "⚠️ Sin respuesta final."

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
        resp = ask_text_llm(prompt)  # fuerza idioma según selección
        chat_print(f"🤖 LLM: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp, get_selected_voice())
    run_async(worker)

def action_speak():
    chat_print("🎤 Grabando 5s...")
    def worker():
        wav = record_audio()
        user_text = transcribe_audio(wav)  # autodetección de idioma
        chat_print(f"🗣️ Voz→Texto: {user_text}")
        resp = ask_text_llm(user_text or "Hola")  # salida en idioma de la UI
        chat_print(f"🤖 LLM: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp, get_selected_voice())
    run_async(worker)

def action_vision():
    fp = filedialog.askopenfilename(
        title="Selecciona una imagen",
        filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    if not fp:
        return
    chat_print(f"🖼️ Imagen: {fp}")
    def worker():
        resp = perceive_and_reply(fp, breve=brief_var.get())
        chat_print(f"🧠 Respuesta: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp, get_selected_voice())
    run_async(worker)

def action_photo_analysis():
    path, err = capture_frame_to("frame.jpg", preview_ms=1500)
    if err:
        chat_print(err)
        return
    chat_print(f"📷 Foto capturada: {path}")
    def worker():
        resp = perceive_and_reply(path, breve=brief_var.get())
        chat_print(f"🧠 Respuesta: {resp}\n")
        if tts_var.get():
            speak_with_piper(resp, get_selected_voice())
    run_async(worker)

# ================== Tkinter UI ==================
root = tk.Tk()
root.title("Asistente Multimodal (MiniCPM-V + Llama3)")
root.geometry("880x640")

chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=100, height=28, state="normal")
chat_box.pack(padx=10, pady=10)

bottom = tk.Frame(root)
bottom.pack(fill=tk.X, padx=10)

entry = tk.Entry(bottom, width=50)
entry.pack(side=tk.LEFT, padx=5)

btn_send = tk.Button(bottom, text="Enviar", command=action_send_text)
btn_send.pack(side=tk.LEFT, padx=5)

btn_speak = tk.Button(bottom, text="Hablar 🎤", command=action_speak)
btn_speak.pack(side=tk.LEFT, padx=5)

btn_vision = tk.Button(bottom, text="Visión 🖼️", command=action_vision)
btn_vision.pack(side=tk.LEFT, padx=5)

btn_photo = tk.Button(bottom, text="📷 Foto + Análisis", command=action_photo_analysis)
btn_photo.pack(side=tk.LEFT, padx=5)

# Opciones
opts = tk.Frame(root)
opts.pack(fill=tk.X, padx=10, pady=5)

brief_var = tk.BooleanVar(value=True)
chk_brief = tk.Checkbutton(opts, text="Modo breve", variable=brief_var)
chk_brief.pack(side=tk.LEFT, padx=5)

tts_var = tk.BooleanVar(value=True)
chk_tts = tk.Checkbutton(opts, text="Leer con Piper", variable=tts_var)
chk_tts.pack(side=tk.LEFT, padx=5)

# Etiquetas amigables para el menú de voces
VOICE_LABELS = {
    "es_male": "Español (Masculino)",
    "en_female": "Inglés (Femenino)",
    "en_male": "Inglés (Masculino)"
}

# Variable de selección (muestra etiquetas, guarda la elegida)
lang_var = tk.StringVar(value=VOICE_LABELS["es_male"])

# Menú con etiquetas claras
lang_menu = tk.OptionMenu(opts, lang_var, *VOICE_LABELS.values())
lang_menu.pack(side=tk.LEFT, padx=5)

# Mapear etiqueta -> clave VOICE_MODELS
def get_selected_voice():
    for key, label in VOICE_LABELS.items():
        if label == lang_var.get():
            return key
    return "es_male"  # por defecto

chat_print("✅ Listo.\n"
           " - 'Enviar' → chat solo texto.\n"
           " - 'Hablar' → grabar voz y transcribir (mejor reconocimiento).\n"
           " - 'Visión' → elegir imagen desde archivo.\n"
           " - '📷 Foto + Análisis' → capturar cámara y analizar.\n"
           "Opciones: 'Modo breve', 'Leer con Piper', elegir voz (idioma+género).")

root.mainloop()
