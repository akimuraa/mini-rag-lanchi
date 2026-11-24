# mini-rag-lanchi

Proyecto NLP UAI 2026: Mini-RAG para Lang-Chi (Grupo 5)

## Requisitos

- Python 3.13 (probado con 3.13.17)
- Dependencias: `pip install -r requirements.txt`
- Ollama con los modelos locales: `ollama pull qwen3:4b` y `ollama pull gemma3:4b`

## Datos

- `data/metadata.csv`: los 48 documentos seleccionados, con su fuente y condiciones de uso.
- `data/corpus/`: texto de los 40 documentos que se pudieron obtener (`doc_XX.txt`).
- `data/preguntas.csv`: 30 preguntas (7 de dev y 23 de test; 4 sin respuesta en el corpus).

Para volver a armar el corpus:

```
python descargar_corpus.py
```

Si el script no logra descargar algún documento, hay que guardarlo a mano como `data/corpus/doc_XX.txt` y volver a correrlo.
