# mini-rag-lanchi

Proyecto NLP UAI 2026: Mini-RAG para Lang-Chi (Grupo 5)

## Requisitos

- Python 3.13 (probado con 3.13.17)
- Dependencias: `pip install -r requirements.txt`
- Ollama con los modelos locales: `ollama pull qwen3:4b-instruct`, `ollama pull qwen3:4b` y `ollama pull gemma3:4b`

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

Configuración elegida con dev: **BM25 + oraciones con título, k = 4** (`v2_bm25`); ver R5 en `docs/decisiones.md`.

Generación (con Ollama abierto; en un computador local, unos 5 a 7 segundos por pregunta):

```
python evaluar.py --configs v1_bm25 v2_bm25 --split dev --modelo qwen3:4b-instruct --salida results/dev_prompts
python evaluar.py --configs v2_bm25 --modos closed rag oraculo --modelo qwen3:4b-instruct --salida results/qwen3
python evaluar.py --configs oraciones_bm25 --modelo qwen3:4b-instruct --salida results/prompt_basico
python evaluar.py --configs v2_bm25 --modos closed rag oraculo --modelo gemma3:4b --salida results/gemma3
python resumir_anotaciones.py      # tabla de respuestas y acuerdo entre anotadoras
```

## Probar el sistema

```
python chat.py --config v2_bm25 --modelo qwen3:4b-instruct
```

## Resultados de respuestas (test, anotación manual)

[Pegar aquí la tabla de results/tabla_respuestas.csv.] Acuerdo entre anotadoras: __ % (kappa = __).

Justificación de cada cambio: [docs/decisiones.md](docs/decisiones.md). Explicación de cada módulo: [docs/explicacion_codigo.md](docs/explicacion_codigo.md).

## Configuración recomendada

BM25 + fragmentos por oraciones con título + k = 4 + prompt equilibrado + `qwen3:4b-instruct`.

## Limitaciones

- Corpus de 40 de los 48 documentos previstos: 8 sitios bloquearon la descarga (D4 en `docs/decisiones.md`).
- Dev tiene solo 6 preguntas con respuesta y ninguna numérica, así que las decisiones se tomaron con poca evidencia.
- Las métricas automáticas de respuesta son aproximadas; la tabla oficial es la de anotación manual.
- Las páginas web pueden cambiar: `descargar_corpus.py` podría no reproducir exactamente el mismo texto.

## Equipo

| Integrante | Rol |
|---|---|
| Catalina Gutierrez | Datos y evaluación |
| Amara Kimura | Recuperación y repositorio |
| Yulissa Espitia | Generación y prompts |