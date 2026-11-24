import glob
import os

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

DOCS_PATH = "data/corpus/*.txt"
CHUNK_SIZE = 500
TOP_K = 3
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3:4b"

# 1. Cargar documentos
docs = []
for path in glob.glob(DOCS_PATH):
    with open(path, encoding="utf-8") as f:
        docs.append((os.path.basename(path), f.read()))

# 2. Dividir en chunks
chunks = []
sources = []
for name, text in docs:
    for i in range(0, len(text), CHUNK_SIZE):
        chunks.append(text[i:i + CHUNK_SIZE])
        sources.append(name)

# 3. Embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)


def retrieve(query, k=TOP_K):
    q = model.encode([query])[0]
    sims = embeddings @ q / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q))
    idx = np.argsort(sims)[::-1][:k]
    return [(chunks[i], sources[i]) for i in idx]


def answer(query):
    context = "\n\n".join(c for c, _ in retrieve(query))
    prompt = f"Contexto:\n{context}\n\nPregunta: {query}\nRespuesta:"
    r = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt, "stream": False})
    return r.json()["response"]


if __name__ == "__main__":
    while True:
        q = input("Pregunta: ")
        if q == "salir":
            break
        print(answer(q))
