# Registro de decisiones

Cada fila es un cambio respecto de la versión de la IA (v0): qué cambió, por qué y con qué
métrica se midió. Las cifras se llenan con `results/resumen_total.csv` (notebook, paso 9) y
`results/tabla_respuestas.csv` (paso 10). Las decisiones de prompt se tomaron **solo con
dev**; la tabla final es sobre **test** (20 preguntas con respuesta + 3 sin respuesta).

> Los espacios `__` se completan con los resultados de la corrida final.

## Generación y prompts (Yuli)

| # | Cambio | Por qué (fundamento) | Métrica | Antes → después |
|---|---|---|---|---|
| G1 | `think=False` + limpieza de `</think>` huérfano | qwen3 es un modelo con razonamiento. En la primera corrida devolvía su razonamiento en inglés ("Okay, let's tackle this question…") dentro de la respuesta, lo que la ensucia y la hace 3 a 5 veces más lenta | seg/pregunta; correcta_auto | __ → __ |
| G2 | Prompt `basico` → `estricto` | Sin instrucciones, el LLM mezcla el contexto con su conocimiento previo (que puede estar desactualizado, p. ej. 87 vs. 90 problemas GES) e inventa cuando la respuesta no está. Se le pide usar solo los fragmentos y una frase fija de abstención | alucinación (preguntas sin respuesta) | __ → __ |
| G3 | Prompt `estricto` → `equilibrado` | El prompt estricto hizo que el modelo se abstuviera de más (falsa abstención 0,50 en la prueba anterior). Se separa "no inventar datos" de "no responder" y se pide combinar fragmentos | falsa_abst (dev) | __ → __ |
| G4 | Fragmentos numerados con título y cita `[n]` | Permite verificar de qué documento sale cada respuesta (trazabilidad) y ayuda al modelo a no mezclar documentos que se solapan (doc_29/doc_30, doc_32/doc_33) | % respuestas con cita | __ |
| G5 | `temperature=0`, `seed=42` | Reproducibilidad: misma pregunta, misma respuesta | — | — |
| G6 | Comparar closed-book / RAG / oráculo | Separa errores de **recuperación** (oráculo bien, RAG mal) de errores de **generación** (oráculo mal) | correctas (anotación) | ver tabla |
| G7 | qwen3:4b vs. gemma3:4b | Los dos modelos recomendados; se elige por exactitud, alucinación y tiempo | correctas, alucinaciones, seg/pregunta | ver tabla |

### Tabla de respuestas (test, anotación manual)

| Modelo | Modo | Correctas | Parciales | Incorrectas | Alucinaciones | Abstenciones correctas | Abstenciones falsas |
|---|---|---|---|---|---|---|---|
| qwen3:4b | v0 (prompt básico) | | | | | | |
| qwen3:4b | closed-book | | | | | | |
| qwen3:4b | RAG (v2) | | | | | | |
| qwen3:4b | oráculo | | | | | | |
| gemma3:4b | closed-book | | | | | | |
| gemma3:4b | RAG (v2) | | | | | | |
| gemma3:4b | oráculo | | | | | | |

Acuerdo entre anotadoras: __ % (kappa = __).

### Lectura esperada (completar con lo observado)

- **closed-book bajo** → el modelo no sabe estos datos chilenos y específicos (plazos, montos,
  tramos); el RAG es necesario.
- **oráculo ≫ RAG** → lo que falla es la recuperación (ver tabla de Amara).
- **oráculo ≈ RAG, ambos bajos** → lo que falla es la generación o el prompt.
- **alucinaciones en closed-book** en las preguntas sin respuesta (t21–t23) frente a las
  **abstenciones** con RAG: muestra el efecto del prompt.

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
| D5 | doc_21 corregido | Convertido de UTF-16 a UTF-8. Al validar la línea base, la v0 se caía. Se convertía el texto en basura sin avisar y el documento quedaba casi sin palabras para TF-IDF y BM25 | 
