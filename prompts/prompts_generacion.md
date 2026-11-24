# Prompts de generación

Todos están en `src/generator.py`. Se eligen con el campo `prompt` de cada configuración
de `evaluar.py`. La elección entre ellos se hizo **solo con las preguntas de dev**, para no
ajustar el sistema a las preguntas de test.

## 1. `basico` (v0, el de la IA)

```
Contexto:
<fragmentos>

Pregunta: <pregunta>
Respuesta:
```

Problemas: no dice que use solo el contexto (el modelo completa con lo que "sabe"), no
dice qué hacer si la respuesta no está (inventa) y no pide citar la fuente.

## 2. `estricto` (v1)

Mensaje de sistema:

```
Eres un asistente de Lang-Chi que orienta a personas en Chile sobre el sistema de salud
(Fonasa, Isapres, GES/AUGE, Ley Ricarte Soto, Ley de Urgencia, licencias médicas, CESFAM, SAPU, SAR,
derechos de los pacientes, reclamos y programas del MINSAL).
Reglas:
1. Responde ÚNICAMENTE con información de los fragmentos entregados.
2. Si los fragmentos no contienen la respuesta, responde exactamente: "No lo sé: la información no está en los documentos."
3. Responde en español, en una o dos oraciones, de forma directa.
4. Al final indica entre corchetes el número del fragmento usado, por ejemplo [2].
```

Los fragmentos se numeran `[1] (título del documento) texto...` para que el modelo pueda citarlos.

En la primera prueba (con el corpus anterior), este prompt eliminó las alucinaciones, pero
el modelo se abstenía de más: decía "No lo sé" en preguntas que sí tenían respuesta.

## 3. `equilibrado` (v2)

Mismo contexto y misma persona, con reglas que separan "no inventar" de "no responder":

```
Reglas:
1. Usa solo la información de los fragmentos numerados; no agregues datos de tu propio conocimiento
   (cifras, plazos, montos, nombres).
2. Si la respuesta está en los fragmentos, aunque sea en parte o repartida en varios, respóndela
   y combínala. No te abstengas solo porque la pregunta use otras palabras que el documento.
3. Solo si NINGÚN fragmento trata lo que se pregunta, responde exactamente: "No lo sé: la información no está en los documentos."
4. Responde en español de Chile, claro y breve (máximo tres oraciones). Si la pregunta es de sí o
   no, parte con "Sí" o "No".
5. Termina citando entre corchetes los fragmentos usados, por ejemplo [1] o [2][3].
```

- La regla 2 apunta a las preguntas **coloquiales** ("me sale gratis", "el remedio para la
  presión") y **multi-documento** (t20), donde el vocabulario de la pregunta no calza con el del
  documento.
- La regla 4 facilita evaluar las preguntas de sí/no (t01, t07, t11, d01, d03).

## 4. `closed` (closed-book)

```
<misma persona>
Responde la pregunta en español, de forma breve (máximo tres oraciones).
Si no sabes la respuesta, responde exactamente: "No lo sé: la información no está en los documentos."
```

No recibe fragmentos. Mide cuánto sabe el modelo sin el RAG.

## Parámetros del LLM

| parámetro | valor | por qué |
|---|---|---|
| `temperature` | 0 | respuestas reproducibles; no buscamos creatividad |
| `seed` | 42 | reproducibilidad |
| `num_ctx` | 8192 | caben k = 4 fragmentos + instrucciones sin cortar |
| `think` | `False` (solo qwen3) | no queremos el razonamiento en la respuesta; además es más rápido |
