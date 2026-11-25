# Explicación del código

```
data/metadata.csv         id, título y fuente de cada documento (Catalina)
data/preguntas.csv        preguntas de dev y test con documento y respuesta esperada (Catalina)
data/corpus/doc_XX.txt    texto de cada documento (lo genera descargar_corpus.py)
descargar_corpus.py       arma data/corpus desde los originales o desde url_descarga
v0_crudo/rag_crudo.py     versión de la IA, sin modificar (etiqueta v0-ia-cruda)
validar_v0.py             compara la v0 cruda con su réplica (config v0) de evaluar.py
src/chunking.py           carga del corpus y fragmentación
src/retrievers.py         TF-IDF, BM25, denso e híbrido
src/generator.py          prompts y cliente de Ollama
src/rag.py                pipeline configurable y modos rag / closed / oráculo
evaluar.py                métricas de recuperación y de respuesta, plantillas de anotación
resumir_anotaciones.py    tabla de respuestas y acuerdo entre anotadoras
chat.py                   interfaz de terminal
mini_rag_colab.ipynb      notebook que corre todo en Colab (GPU T4)
```

## Flujo

```
pregunta ──► recuperador (k fragmentos) ──► prompt + fragmentos numerados ──► LLM (Ollama) ──► respuesta + fuentes
                 ▲                                                              
   corpus ─► fragmentos (oraciones + título)                                     
```

## 1. Ingesta (`descargar_corpus.py`, `src/chunking.py`)

- Cada documento queda como `data/corpus/doc_XX.txt`; la primera línea es el título.
- `cargar_corpus` toma el título desde `metadata.csv`.
- HTML → texto con BeautifulSoup (se eliminan menús, scripts y pies de página); PDF → texto con `pypdf`.

## 2. Fragmentación (`src/chunking.py`)

- **v0 (`caracteres`)**: ventanas de 500 caracteres. Corta palabras y oraciones y el fragmento
  pierde el contexto ("El plazo es de 15 días": ¿plazo de qué?).
- **Mejorada (`oraciones`)**: junta oraciones completas hasta ~600 caracteres, repite la última
  oración en el fragmento siguiente (solape) y antepone `[título del documento]`.

## 3. Recuperación (`src/retrievers.py`)

Todos los recuperadores tienen `buscar(pregunta, k) → [(índice del fragmento, score)]; RAG.recuperar lo convierte en (Fragmento, score)`.

- **TF-IDF**: bolsa de palabras ponderada, con unigramas y bigramas, sin tildes ni stopwords.
- **BM25**: como TF-IDF, pero satura la frecuencia y normaliza por largo del fragmento.
- **Denso**: embeddings de `sentence-transformers` y similitud coseno. La v0 usa un modelo
  en inglés; la mejora usa `paraphrase-multilingual-MiniLM-L12-v2`.
- **Híbrido**: fusión por rango recíproco (RRF) de BM25 y denso: `score = Σ 1/(60 + rango)`.

## 4. Generación (`src/generator.py`)

- `construir_mensajes` arma el prompt según la configuración: `basico`, `estricto`,
  `equilibrado` o `closed`. El texto completo de cada uno está en `prompts/prompts_generacion.md`.
- Los fragmentos se numeran `[n] (título) texto` para que el modelo cite la fuente.
- `OllamaLLM.generar` llama a `POST /api/chat` de Ollama con `temperature=0`, `seed=42` y
  `num_ctx=8192`. Solo a los modelos qwen3 les envía `think=False`.
- `limpiar_salida` borra el razonamiento que qwen3 a veces devuelve igual
  (`<think>…</think>` o texto seguido de un `</think>` sin cierre previo).

## 5. Modos (`src/rag.py`)

| modo | qué recibe el LLM | para qué sirve |
|---|---|---|
| `closed` | solo la pregunta | línea base: ¿el modelo ya lo sabía? |
| `rag` | los k fragmentos recuperados | el sistema real |
| `oraculo` | los k mejores fragmentos **del documento correcto** | techo: recuperación perfecta |

## 6. Evaluación (`evaluar.py`, `resumir_anotaciones.py`)

- **Recuperación**: Hit@1, Hit@3, Hit@5, Hit@k y MRR. Si `doc_esperado` es `doc_12|doc_13`,
  cualquiera de los dos cuenta como acierto.
- **Respuesta (automática, aproximada)**: porcentaje de palabras clave de la respuesta esperada
  presentes en la generada (≥ 60 % correcta, ≥ 30 % parcial), y detección de la frase de
  abstención para medir falsa abstención y alucinación.
- **Respuesta (manual, la oficial)**: `evaluar.py` deja `results/*/anotacion_*.csv` con
  las columnas `etiqueta_1` y `etiqueta_2`. `resumir_anotaciones.py` arma la tabla de correctas,
  parciales, alucinaciones y abstenciones y calcula el acuerdo (kappa de Cohen).
