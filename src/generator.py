"""
Generación de respuestas con un LLM local servido por Ollama.

Prompts que se comparan (todos en prompts/prompts_generacion.md):
- "basico"     : el de la v0 (contexto + pregunta, sin reglas).
- "estricto"   : responder SOLO con los fragmentos, decir "No lo sé" si no
                 está y citar el fragmento [n]. Reduce alucinaciones, pero en
                 la primera prueba el modelo se abstenía de más.
- "equilibrado": igual que "estricto", pero pide responder aunque la
                 información esté solo en parte y abstenerse solo si NINGÚN
                 fragmento trata el tema. Busca bajar la falsa abstención sin
                 volver a alucinar.
- "closed"     : sin fragmentos (closed-book). Mide lo que el modelo "sabe"
                 por sí solo; sirve de línea base para ver cuánto aporta el RAG.

Sobre qwen3:4b: es un modelo con razonamiento. En la primera corrida, aun
enviando think=False, las respuestas venían con el razonamiento en inglés
("Okay, let's tackle this question...") seguido de "</think>" y la respuesta.
Eso ensuciaba la evaluación. Ahora:
  1. se envía `think` solo a modelos qwen3 (gemma3 no lo soporta),
  2. se ignora el campo `thinking` que devuelve Ollama,
  3. limpiar_salida() borra bloques <think>...</think> y también todo lo que
     haya antes de un "</think>" huérfano.
"""
import re

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
FRASE_NO_SE = "No lo sé: la información no está en los documentos."

REGLAS_COMUNES = """Eres un asistente de Lang-Chi que orienta a personas en Chile sobre el sistema de salud
(Fonasa, Isapres, GES/AUGE, Ley Ricarte Soto, Ley de Urgencia, licencias médicas, CESFAM, SAPU, SAR,
derechos de los pacientes, reclamos y programas del MINSAL)."""

SISTEMA_ESTRICTO = f"""{REGLAS_COMUNES}
Reglas:
1. Responde ÚNICAMENTE con información de los fragmentos entregados.
2. Si los fragmentos no contienen la respuesta, responde exactamente: "{FRASE_NO_SE}"
3. Responde en español, en una o dos oraciones, de forma directa.
4. Al final indica entre corchetes el número del fragmento usado, por ejemplo [2]."""

SISTEMA_EQUILIBRADO = f"""{REGLAS_COMUNES}
Reglas:
1. Usa solo la información de los fragmentos numerados; no agregues datos de tu propio conocimiento
   (cifras, plazos, montos, nombres).
2. Si la respuesta está en los fragmentos, aunque sea en parte o repartida en varios, respóndela
   y combínala. No te abstengas solo porque la pregunta use otras palabras que el documento.
3. Solo si NINGÚN fragmento trata lo que se pregunta, responde exactamente: "{FRASE_NO_SE}"
4. Responde en español de Chile, claro y breve (máximo tres oraciones). Si la pregunta es de sí o
   no, parte con "Sí" o "No".
5. Termina citando entre corchetes los fragmentos usados, por ejemplo [1] o [2][3]."""

SISTEMA_CLOSED = f"""{REGLAS_COMUNES}
Responde la pregunta en español, de forma breve (máximo tres oraciones).
Si no sabes la respuesta, responde exactamente: "{FRASE_NO_SE}\""""

PROMPTS = ["basico", "estricto", "equilibrado"]


def _formatear_contexto(fragmentos) -> str:
    return "\n\n".join(f"[{n}] ({f.titulo}) {f.texto}" for n, f in enumerate(fragmentos, 1))


def construir_mensajes(pregunta: str, fragmentos, prompt: str = "equilibrado") -> list[dict]:
    if prompt == "closed" or not fragmentos and prompt != "basico":
        return [{"role": "system", "content": SISTEMA_CLOSED},
                {"role": "user", "content": pregunta}]
    if prompt == "basico":
        contexto = "\n\n".join(f.texto for f in fragmentos)
        return [{"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}\nRespuesta:"}]
    sistema = {"estricto": SISTEMA_ESTRICTO, "equilibrado": SISTEMA_EQUILIBRADO}[prompt]
    contexto = _formatear_contexto(fragmentos)
    return [
        {"role": "system", "content": sistema},
        {"role": "user", "content": f"Fragmentos:\n{contexto}\n\nPregunta: {pregunta}"},
    ]


def limpiar_salida(texto: str) -> str:
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL)
    if "</think>" in texto:                      # razonamiento sin etiqueta de apertura
        texto = texto.rsplit("</think>", 1)[1]
    return texto.strip()


class OllamaLLM:
    def __init__(self, modelo: str = "qwen3:4b", temperatura: float = 0.0,
                 url: str = OLLAMA_URL, pensar: bool = False, timeout: int = 600):
        self.modelo, self.temperatura, self.url = modelo, temperatura, url
        self.pensar, self.timeout = pensar, timeout

    def generar(self, mensajes: list[dict]) -> str:
        payload = {
            "model": self.modelo,
            "messages": mensajes,
            "stream": False,
            "options": {"temperature": self.temperatura, "num_ctx": 8192, "seed": 42},
        }
        if self.modelo.startswith("qwen3"):
            payload["think"] = self.pensar
        r = requests.post(self.url, json=payload, timeout=self.timeout)
        r.raise_for_status()
        return limpiar_salida(r.json()["message"]["content"])
