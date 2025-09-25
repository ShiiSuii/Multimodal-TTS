import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch
import cv2
from ultralytics import YOLO

# Configuración
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"

# Selección dinámica de modelo Whisper
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 2)
    if free_mem > 2800:
        whisper_size = "small"
    elif free_mem > 1500:
        whisper_size = "base"
    else:
        whisper_size = "tiny"
else:
    whisper_size = "small"

print(f"📦 Cargando Whisper: {whisper_size} en {device}")
whisper_model = whisper.load_model(whisper_size, device=device)

# YOLOv8 para detección de objetos
yolo_model = YOLO("yolov8n.pt")

def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    print("🎤 Grabando... habla ahora")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype=np.int16)
    sd.wait()
    recording = recording / np.max(np.abs(recording))
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((recording * 32767).astype(np.int16).tobytes())
    print("✅ Grabación terminada:", filename)

def transcribe_audio(filename=AUDIO_INPUT):
    print("📝 Transcribiendo audio...")
    result = whisper_model.transcribe(filename, language="es")
    return result["text"].strip()

def detect_objects():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return "No se pudo capturar imagen."

    results = yolo_model(frame)
    objects = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = r.names[cls]
            objects.append(label)

    if objects:
        return f"Detecto: {', '.join(set(objects))}"
    else:
        return "No detecto objetos claros."

def ask_ollama(prompt: str, model: str = "llama3") -> str:
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

def speak_with_piper(text: str, voice_model: str = VOICE_MODEL, wav_file: str = WAV_FILE):
    cmd = ["piper", "--model", voice_model, "--output-file", wav_file]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", wav_file])

if __name__ == "__main__":
    print("🤖 Modo asistente iniciado.")
    print(" - Escribe un mensaje o presiona ENTER para hablar.")
    print(" - Escribe 'salir' para terminar.\n")

    while True:
        user_input = input("👉 Tu mensaje (ENTER = grabar voz): ").strip()

        if user_input.lower() == "salir":
            print("👋 Hasta luego.")
            break

        if user_input == "":  # Modo voz
            record_audio()
            pregunta = transcribe_audio()
        else:  # Modo texto
            pregunta = user_input

        print("🙋 Pregunta:", pregunta)

        if "qué ves" in pregunta.lower() or "qué cosas ves" in pregunta.lower():
            descripcion = detect_objects()
            print("📷 Cámara:", descripcion)
            respuesta = ask_ollama(f"La cámara muestra lo siguiente: {descripcion}. Responde de forma natural en español.")
        else:
            respuesta = ask_ollama(pregunta)

        print("\n🤖 LLM dice:", respuesta)
        speak_with_piper(respuesta)
