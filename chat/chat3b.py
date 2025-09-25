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

# Detectar GPU y memoria disponible
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    free_mem = torch.cuda.mem_get_info()[0] / (1024 ** 2)  # en MiB
    print(f"🖥️ GPU detectada - memoria libre: {free_mem:.2f} MiB")
    if free_mem > 2800:
        model_size = "small"   # más preciso, requiere más VRAM
    elif free_mem > 1500:
        model_size = "base"    # balance entre velocidad/precisión
    else:
        model_size = "tiny"    # entra seguro en GPU chica
else:
    print("⚠️ No hay GPU disponible, usando CPU")
    model_size = "small"  # en CPU podemos usar small (más lento pero preciso)

print(f"📦 Cargando Whisper modelo: {model_size} en {device}")
whisper_model = whisper.load_model(model_size, device=device)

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
