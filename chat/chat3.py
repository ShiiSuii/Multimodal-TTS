import subprocess
import sounddevice as sd
import numpy as np
import whisper
import wave
import torch

# Configuración
VOICE_MODEL = "/home/pablo/llm/es_ES-davefx-medium.onnx"
WAV_FILE = "respuesta.wav"
AUDIO_INPUT = "input.wav"

# Detectar si hay GPU disponible
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Usando dispositivo: {device}")

# Cargar Whisper (modelo small para mejor precisión)
whisper_model = whisper.load_model("small", device=device)

def record_audio(filename=AUDIO_INPUT, duration=5, samplerate=16000):
    """Graba audio desde el micrófono"""
    print("🎤 Grabando... habla ahora")
    recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype=np.int16)
    sd.wait()

    # Normalizar volumen
    recording = recording / np.max(np.abs(recording))

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes((recording * 32767).astype(np.int16).tobytes())
    print("✅ Grabación terminada:", filename)

def transcribe_audio(filename=AUDIO_INPUT):
    """Convierte audio a texto con Whisper (parámetros mejorados)"""
    print("📝 Transcribiendo audio...")
    result = whisper_model.transcribe(
        filename,
        language="es",
        temperature=0.0,
        beam_size=5,
        best_of=5
    )
    text = result["text"].strip()
    print("📜 Texto reconocido:", text)
    return text

def ask_ollama(prompt: str, model: str = "llama3") -> str:
    """Consulta a Ollama y devuelve la respuesta"""
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

def speak_with_piper(text: str, voice_model: str = VOICE_MODEL, wav_file: str = WAV_FILE):
    """Convierte texto a voz usando Piper"""
    cmd = ["piper", "--model", voice_model, "--output-file", wav_file]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", wav_file])

if __name__ == "__main__":
    while True:
        input("👉 Presiona ENTER para grabar (o CTRL+C para salir) ")
        record_audio()
        pregunta = transcribe_audio()
        if not pregunta:
            continue
        respuesta = ask_ollama(pregunta)
        print("\n🤖 LLM dice:", respuesta)
        speak_with_piper(respuesta)
