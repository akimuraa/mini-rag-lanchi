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

## Versión de la IA (v0)

`v0_crudo/rag_crudo.py` es el código tal como lo generó la IA (etiqueta `v0-ia-cruda`). El prompt que se usó está en `prompts/prompt_v0.md`.

```
python v0_crudo/rag_crudo.py      # chat; escribir "salir" para terminar
python validar_v0.py test         # comprueba que la config v0 de evaluar.py da lo mismo que la v0 cruda
```

## Reproducir los resultados

Recuperación, sin LLM. Cada configuración cambia una sola cosa respecto de la anterior:

```
python evaluar.py --sin-llm --split dev --salida results/recuperacion_dev
```

```
python evaluar.py --sin-llm --split test --salida results/recuperacion
```

Resultados en test (20 preguntas con documento esperado):

| Configuración | Fragmentos | Recuperador | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|---|
| v0 (IA) | 500 caracteres | MiniLM inglés | 0,30 | 0,45 | 0,50 | 0,408 |
| v0_tfidf | 500 caracteres | TF-IDF | 0,70 | 0,90 | 0,95 | 0,801 |
| dense_multi | 500 caracteres | MiniLM multilingüe | 0,60 | 0,85 | 0,90 | 0,728 |
| oraciones_tfidf | oraciones + título | TF-IDF | 0,60 | 0,95 | 0,95 | 0,750 |
| oraciones_dense | oraciones + título | MiniLM multilingüe | 0,55 | 0,80 | 0,90 | 0,680 |
| oraciones_hybrid | oraciones + título | BM25 + denso (RRF) | 0,80 | 0,85 | 0,85 | 0,833 |
| **oraciones_bm25 / v2_bm25** | oraciones + título | **BM25** | **0,80** | **0,95** | **0,95** | **0,858** |
