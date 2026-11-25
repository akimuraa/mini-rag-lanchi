# Registro de decisiones

Cada fila es un cambio respecto de la versión de la IA (v0): qué cambió, por qué y con qué
métrica se midió. Las decisiones de prompt y de configuración se tomaron **solo con dev**
(7 preguntas); los resultados finales son sobre **test** (20 preguntas con respuesta + 3 sin
respuesta). Corpus: 40 documentos (ver D4).

> Las métricas de respuesta de la sección de generación son las **automáticas** de
> `evaluar.py` (cobertura de palabras clave de la respuesta esperada). Son aproximadas y
> favorecen las respuestas largas. La tabla oficial sale de la anotación manual
> (`results/*/anotacion_*.csv` → `python resumir_anotaciones.py`).

## Generación y prompts (Yuli)

| # | Cambio | Por qué (fundamento) | Métrica | Antes → después |
|---|---|---|---|---|
| G1 | `qwen3:4b` → `qwen3:4b-instruct` (misma familia y tamaño, versión sin razonamiento) | `qwen3:4b` es un modelo "thinking": aun con `think=False` escribía su razonamiento en inglés ("Okay, the user is asking…") antes de responder. Eso ensucia la respuesta y la hace muy lenta | segundos por pregunta (prueba "capital de Chile") | **74,6 s → 3,2 s** |
| G2 | Limpieza de `<think>…</think>` y de `</think>` huérfano en `limpiar_salida` | Respaldo por si el modelo igual emite razonamiento | — | — |
| G3 | Prompt `basico` → `estricto` (v1): usar solo los fragmentos, frase fija de abstención, citar `[n]` | Sin reglas, el LLM completa con conocimiento propio e inventa cuando la respuesta no está | alucinación (dev) | ver tabla dev |
| G4 | Prompt `estricto` → `equilibrado` (v2): responder aunque la info esté en parte o repartida; abstenerse solo si nada trata el tema | El estricto se abstenía de más | correctas (dev) | **3/6 → 4/6** |
| G5 | Fragmentos numerados `[n] (título) texto` + cita | Trazabilidad: se ve de qué documento sale cada respuesta | — | — |
| G6 | `temperature=0`, `seed=42`, `num_ctx=8192` | Reproducibilidad; caben k = 4 fragmentos | — | — |
| G7 | Comparar closed-book / RAG / oráculo | Separar errores de recuperación de errores de generación | correctas (test) | ver tabla |
| G8 | qwen3:4b-instruct vs. gemma3:4b | Los dos modelos recomendados | correctas, alucinación, seg/pregunta | ver tabla |

### Elección del prompt (dev, qwen3:4b-instruct, BM25, k = 4)

| Prompt | Correctas | Parciales | Incorrectas | Falsa abstención | Sin respuesta bien abstenida |
|---|---|---|---|---|---|
| estricto (v1) | 3/6 | 1/6 | 2/6 | 0/6 | 1/1 |
| **equilibrado (v2)** | **4/6** | 0/6 | 2/6 | 0/6 | 1/1 |

Se elige **equilibrado**. Las dos incorrectas (d01, d03) son las mismas con ambos prompts.

### Resultados en test (BM25, oraciones + título, prompt equilibrado, k = 4)

20 preguntas con respuesta + 3 sin respuesta (t21–t23). Etiquetas automáticas.

| Modelo | Modo | Correctas | Parciales | Incorrectas | Abstención falsa | Alucinaciones (de 3) | Abstención correcta (de 3) | s/pregunta |
|---|---|---|---|---|---|---|---|---|
| qwen3:4b-instruct | closed-book | 1 | 2 | 6 | 11 | 1 | 2 | 1,6 |
| qwen3:4b-instruct | **RAG** | **12** | 4 | 2 | 2 | **0** | **3** | 5,9 |
| qwen3:4b-instruct | oráculo | 13 | 3 | 2 | 2 | 0 | 3 | 5,5 |
| gemma3:4b | closed-book | 2 | 4 | 6 | 8 | 1 | 2 | 2,6 |
| gemma3:4b | RAG | 11 | 3 | 3 | 3 | 0 | 3 | 7,5 |
| gemma3:4b | oráculo | 11 | 6 | 2 | 1 | 0 | 3 | 6,0 |

Línea base de prompt (mismo recuperador, prompt `basico` de la IA, k = 3, qwen3:4b-instruct):

| Prompt | Correctas | Parciales | Incorrectas | Abstención falsa | Alucinaciones (de 3) | s/pregunta |
|---|---|---|---|---|---|---|
| basico (IA) | 15 | 3 | 0 | 2 | **1** (t21: inventa el precio de un plan de Isapre) | 14,8 |
| equilibrado (v2) | 12 | 4 | 2 | 2 | **0** | 5,9 |

### Lectura

1. **El RAG es necesario.** Sin documentos (closed-book), qwen3 acierta 1 de 20 y gemma3 2 de 20:
   los datos son chilenos, específicos y recientes (tramos, plazos, decreto GES 2025-2028).
   Con RAG suben a 12 y 11.
2. **La recuperación ya no es el cuello de botella.** El oráculo (recuperación perfecta) mejora
   solo 1 pregunta respecto del RAG (13 vs. 12 con qwen3; 11 vs. 11 con gemma3). Esto calza con
   Hit@5 = 0,95 de BM25 (tabla de Amara). Los errores que quedan son de **generación**:
   - t02 (edad de las cargas): se abstiene tanto en RAG como en oráculo.
   - t07 (Dipreca/Capredena) y t11 (Ley de Urgencia "no es gratis"): responden mal aun con el
     documento correcto. Son preguntas de sí/no con matiz.
3. **Prompt básico vs. equilibrado: un trade-off.** El básico saca más "correctas" automáticas,
   pero (a) **alucina** en la pregunta sin respuesta t21 y (b) es 2,5 veces más lento porque da
   respuestas largas, que la métrica automática premia. Para Lang-Chi, que orienta a personas
   sobre salud, **inventar un precio es peor que abstenerse**, por lo que se mantiene el
   prompt equilibrado. Queda como mejora futura bajar sus 2 abstenciones falsas (t02, t15).
4. **qwen3:4b-instruct > gemma3:4b**: 1 correcta más en RAG, una abstención falsa menos y
   más rápido (5,9 vs. 7,5 s). Ambos con 0 alucinaciones en RAG.
5. **Configuración recomendada:** BM25 + fragmentos por oraciones con título + k = 4 + prompt
   equilibrado + `qwen3:4b-instruct`.

### Cómo se obtuvieron (computador local con Ollama, Mac)

```
python evaluar.py --configs v1_bm25 v2_bm25 --split dev --modelo qwen3:4b-instruct --salida results/dev_prompts
python evaluar.py --configs v2_bm25 --modos closed rag oraculo --modelo qwen3:4b-instruct --salida results/qwen3
python evaluar.py --configs oraciones_bm25 --modelo qwen3:4b-instruct --salida results/prompt_basico
python evaluar.py --configs v2_bm25 --modos closed rag oraculo --modelo gemma3:4b --salida results/gemma3
```

Se intentó primero en Colab, pero se agotó la cuota de GPU, y en CPU `qwen3:4b` tardaba
~75 s por pregunta. Además, varios sitios del gobierno bloquean las descargas desde servidores
fuera de Chile, por lo que el corpus se armó desde un computador local.

## Recuperación (Amara)

| # | Cambio | Por qué | Métrica | Antes → después |
|---|---|---|---|---|
| R0 | Reproducir la v0 como config `v0` de evaluar.py | Medir todas las variantes con el mismo evaluador; `validar_v0.py` comprueba que da lo mismo que la v0 cruda | Hit@3 / MRR (test) | v0 cruda 0,667 / 0,625 · config v0 0,667 / 0,625 |
| R1 | Embedding inglés (`all-MiniLM-L6-v2`) → TF-IDF | Simplificación pedida en el enunciado | Hit@1 / Hit@3 / MRR | 0,30 / 0,45 / 0,408 → 0,70 / 0,90 / 0,801 |
| R2 | → embedding multilingüe | Corpus en español | Hit@1 / Hit@3 / MRR | 0,30 / 0,45 / 0,408 → 0,60 / 0,85 / 0,728 |
| R3 | Chunks de 500 caracteres → oraciones + título | No cortar oraciones; el fragmento conserva de qué documento habla | Hit@3 / MRR | TF-IDF: 0,90 / 0,801 → 0,95 / 0,750 · denso: 0,85 / 0,728 → 0,80 / 0,680 |
| R4 | BM25 e híbrido (RRF) | Términos exactos (Fonasa, PAD, SAPU) + paráfrasis | Hit@3 / MRR | TF-IDF 0,95 / 0,750 → BM25 0,95 / 0,858 · híbrido 0,85 / 0,833 |
| R5 | Configuración final: BM25 con k=4 (`v2_bm25`) en vez de híbrido | Elegida solo con dev: MRR 0,833 vs. 0,653 y Hit@3 1,00 vs. 0,67; además indexa en 0,1 s vs. ~21 s | MRR (test) | híbrido 0,833 → BM25 0,858 |

## Datos y evaluación (Catalina)

| # | Decisión | Por qué |
|---|---|---|
| D1 | 48 documentos oficiales sobre el sistema de salud | Tema útil para la población chilena; fuentes verificables |
| D2 | Separación dev (7) / test (23) | Ajustar prompts y parámetros sin "ver" el test |
| D3 | 4 preguntas sin respuesta | Medir alucinación y abstención |
| D4 | Corpus final de 40 documentos | De los 48 de `metadata.csv` no se pudieron obtener doc_01, 03, 27, 29, 31, 34, 35 y 43. Ninguna pregunta queda sin documento: t10, t11, t12 y t14 tienen otro documento esperado que sí está |
| D5 | doc_21 corregido | Convertido de UTF-16 a UTF-8. Al validar la línea base, la v0 se caía. El código nuevo, en cambio, lo leía ignorando los errores: lo convertía en basura sin avisar y el documento quedaba casi sin palabras para TF-IDF y BM25 | 
