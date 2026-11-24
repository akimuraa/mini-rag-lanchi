# Prompt usado para generar la versión cruda (v0)

Este es el prompt que se le dio a la IA para generar la primera versión del sistema.
La respuesta de la IA está en `v0_crudo/rag_crudo.py` **sin modificaciones**
(etiqueta de git `v0-ia-cruda`).

> Escribe en Python un sistema RAG simple que responda preguntas a partir de unos
> 40 documentos de texto guardados en `data/corpus/*.txt`. Debe dividir los documentos
> en fragmentos, calcular embeddings, recuperar los fragmentos más relevantes para la
> pregunta y generar la respuesta con un modelo local `qwen3:4b` servido por Ollama.
> Un solo archivo, que se pueda ejecutar desde la terminal.

## Qué entregó la IA (resumen)

| Etapa | Decisión de la IA |
|---|---|
| Carga | Lee todos los `data/corpus/*.txt` |
| Fragmentación | Ventanas fijas de 500 caracteres, sin solape (corta palabras y oraciones) |
| Embeddings | `all-MiniLM-L6-v2` (entrenado en inglés) |
| Recuperación | Similitud coseno, k = 3 |
| Prompt | `Contexto: ... Pregunta: ... Respuesta:` sin reglas |
| LLM | `qwen3:4b` vía `/api/generate`, sin desactivar el razonamiento |
| Salida | Solo el texto; no muestra fuentes |

El prompt fue escrito originalmente cuando el tema era otro (geografía); el código
no depende del tema, así que la v0 se corre tal cual sobre el corpus de salud.
