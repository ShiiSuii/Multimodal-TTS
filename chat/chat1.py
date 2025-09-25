import subprocess

def ask_ollama(prompt: str, model: str = "llama3") -> str:
    """Consulta a Ollama y devuelve la respuesta como string"""
    cmd = ["ollama", "run", model, prompt]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

def speak_with_piper(
    text: str,
    voice_model: str = "/home/pablo/llm/es_ES-davefx-medium.onnx",
    wav_file: str = "respuesta.wav"
):
    """Convierte texto a voz usando Piper"""
    cmd = [
        "piper",
        "--model", voice_model,
        "--output-file", wav_file
    ]
    subprocess.run(cmd, input=text, text=True)
    subprocess.run(["aplay", wav_file])

if __name__ == "__main__":
    pregunta = input("👉 Escribe tu pregunta: ")
    respuesta = ask_ollama(pregunta)
    print("\n🤖 LLM dice:", respuesta)
    speak_with_piper(respuesta)
