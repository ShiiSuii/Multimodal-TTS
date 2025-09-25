import base64, requests

# Convertir imagen a base64
with open("perro.jpg", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "model": "minicpm-v",
    "prompt": "Describe en detalle lo que ves en la imagen.",
    "images": [img_b64]
}

resp = requests.post("http://localhost:11434/api/generate", json=payload, stream=True)

for line in resp.iter_lines():
    if line:
        data = line.decode("utf-8")
        print(data)
