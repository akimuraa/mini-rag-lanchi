"""
Evaluación del Mini-RAG sobre data/preguntas.csv.

Columnas que usa de preguntas.csv:
  id, split (test | dev), pregunta, doc_esperado ("doc_12|doc_13" = cualquiera vale),
  respuesta_esperada ("SIN_RESPUESTA: ..." = la respuesta no está en el corpus), tipo.

Métricas de recuperación (solo preguntas con doc_esperado):
  - hit@1, hit@3, hit@5 : algún doc esperado aparece entre los 1/3/5 primeros fragmentos.
  - hit@k               : ... entre los k fragmentos que realmente recibe el LLM.
  - MRR                 : media de 1/rango del primer fragmento de un doc esperado (hasta 10).

Métricas de respuesta (AUTOMÁTICAS y aproximadas; la tabla final sale de la
anotación manual, ver resumir_anotaciones.py):
  - correcta_auto : la respuesta cubre >= 60 % de las palabras clave de la respuesta esperada.
  - parcial_auto  : cubre entre 30 % y 60 %.
  - falsa_abst    : en preguntas CON respuesta, el modelo dice que no sabe.
  - abstencion_ok : en preguntas SIN respuesta, el modelo dice que no sabe.
  - alucinacion   : en preguntas SIN respuesta, el modelo inventa una (1 - abstencion_ok).

Uso:
  python evaluar.py --sin-llm                              # solo recuperación, todas las configs
  python evaluar.py --configs v1 v2 --split dev            # elegir prompt SOLO con dev
  python evaluar.py --configs v2 --modos closed rag oraculo --salida results/qwen3
  python evaluar.py --configs v2 --modos closed rag oraculo --modelo gemma3:4b --salida results/gemma3
"""
import argparse
import csv
import json
import time
from pathlib import Path

from src.rag import MODOS, RAG, ConfigRAG
from src.retrievers import normalizar, tokenizar

MINILM_EN = "sentence-transformers/all-MiniLM-L6-v2"

# Cada configuración cambia UNA cosa respecto de la anterior (ablación).
CONFIGS = {
    # Versión cruda de la IA, reproducida tal cual
    "v0": ConfigRAG("v0", chunking="caracteres", tam_chunk=500, con_titulo=False,
                    recuperador="dense", modelo_denso=MINILM_EN, k=3, prompt="basico"),
    # Simplificación pedida en el enunciado: embeddings -> TF-IDF
    "v0_tfidf": ConfigRAG("v0_tfidf", chunking="caracteres", tam_chunk=500, con_titulo=False,
                          recuperador="tfidf", k=3, prompt="basico"),
    # Embedding multilingüe en vez de uno entrenado solo en inglés
    "dense_multi": ConfigRAG("dense_multi", chunking="caracteres", tam_chunk=500, con_titulo=False,
                             recuperador="dense", k=3, prompt="basico"),
    # Chunking por oraciones + título del documento en cada fragmento
    "oraciones_tfidf": ConfigRAG("oraciones_tfidf", recuperador="tfidf", k=3, prompt="basico"),
    "oraciones_bm25": ConfigRAG("oraciones_bm25", recuperador="bm25", k=3, prompt="basico"),
    "oraciones_dense": ConfigRAG("oraciones_dense", recuperador="dense", k=3, prompt="basico"),
    "oraciones_hybrid": ConfigRAG("oraciones_hybrid", recuperador="hybrid", k=3, prompt="basico"),
    # Prompt estricto (abstención + cita) y k=4
    "v1": ConfigRAG("v1", recuperador="hybrid", k=4, prompt="estricto"),
    "v1_bm25": ConfigRAG("v1_bm25", recuperador="bm25", k=4, prompt="estricto"),
    # Prompt equilibrado (abstención solo si nada trata el tema) y k=4
    "v2": ConfigRAG("v2", recuperador="hybrid", k=4, prompt="equilibrado"),
    "v2_bm25": ConfigRAG("v2_bm25", recuperador="bm25", k=4, prompt="equilibrado"),
}

# Frases específicas de abstención. No se usa "no se " a secas porque respuestas
# correctas como "No, no se puede acceder" se contarían como abstención.
FRASES_NO_SE = ["no lo se", "no tengo informacion", "no tengo esa informacion",
                "no hay informacion", "no se menciona", "no se encuentra en", "no puedo responder",
                "no esta en los documentos", "no aparece en los", "no dispongo",
                "no se especifica", "no se indica", "los fragmentos no", "el contexto no"]


def dice_no_se(respuesta: str) -> bool:
    r = normalizar(respuesta) + " "
    return any(f in r for f in FRASES_NO_SE)


def _raiz(t: str) -> str:
    return t[:5] if not t.isdigit() else t


def cobertura(respuesta: str, esperada: str) -> float:
    """Fracción de palabras clave de la respuesta esperada que aparecen en la generada
    (sin tildes, sin stopwords, comparando los 5 primeros caracteres: 'estudios' ~ 'estudiante')."""
    clave = {_raiz(t) for t in tokenizar(esperada)}
    if not clave:
        return 0.0
    gen = {_raiz(t) for t in tokenizar(respuesta)}
    return len(clave & gen) / len(clave)


def etiqueta_auto(fila: dict) -> str:
    if fila["sin_respuesta"]:
        return "abstencion_correcta" if fila["dice_no_se"] else "alucinacion"
    if fila["dice_no_se"]:
        return "abstencion_falsa"
    c = fila["cobertura"]
    return "correcta" if c >= 0.6 else "parcial" if c >= 0.3 else "incorrecta"


def leer_preguntas(ruta: str, split: str) -> list[dict]:
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    preguntas = []
    for p in filas:
        if split != "todas" and p.get("split", "").strip() != split:
            continue
        esperada = (p.get("respuesta_esperada") or "").strip()
        preguntas.append({
            "id": p["id"].strip(),
            "split": p.get("split", "").strip(),
            "tipo": p.get("tipo", "").strip(),
            "pregunta": p["pregunta"].strip(),
            "docs": [d.strip() for d in (p.get("doc_esperado") or "").split("|") if d.strip()],
            "respuesta": esperada,
            "sin_respuesta": esperada.upper().startswith("SIN_RESPUESTA") or not esperada,
        })
    return preguntas


def evaluar_config(cfg: ConfigRAG, preguntas: list[dict], modos: list[str], con_llm: bool,
                   corpus: str, metadata: str, salida: Path) -> list[dict]:
    t0 = time.time()
    rag = RAG(cfg, corpus, metadata)
    t_indice = time.time() - t0
    ids_corpus = {d["id"] for d in rag.docs}
    faltan = sorted({d for p in preguntas for d in p["docs"]} - ids_corpus)
    if faltan:
        print(f"   ⚠ Documentos esperados que NO están en {corpus}: {faltan}")

    # --- recuperación (no depende del modo ni del LLM) ---
    recup = {}
    for p in preguntas:
        top = rag.recuperar(p["pregunta"], k=max(10, cfg.k))
        docs = [f.doc_id for f, _ in top]
        fila = {"docs_recuperados": docs[:cfg.k]}
        if p["docs"]:
            rango = next((i + 1 for i, d in enumerate(docs) if d in p["docs"]), None)
            fila.update(hit1=int(rango == 1), hit3=int(bool(rango) and rango <= 3),
                        hit5=int(bool(rango) and rango <= 5),
                        hitk=int(bool(rango) and rango <= cfg.k), rr=(1 / rango) if rango else 0.0)
        recup[p["id"]] = fila

    resumenes = []
    for modo in (modos if con_llm else [None]):
        t1 = time.time()
        detalle = []
        for p in preguntas:
            fila = {"id": p["id"], "split": p["split"], "tipo": p["tipo"], "pregunta": p["pregunta"],
                    "doc_esperado": "|".join(p["docs"]), "respuesta_esperada": p["respuesta"],
                    "sin_respuesta": p["sin_respuesta"], **recup[p["id"]]}
            if modo:
                ti = time.time()
                out = rag.responder(p["pregunta"], modo=modo, docs_correctos=p["docs"])
                fila.update(modo=modo, modelo=rag.llm.modelo, respuesta=out["respuesta"],
                            docs_en_contexto=[s["doc"] for s in out["fuentes"]],
                            dice_no_se=dice_no_se(out["respuesta"]),
                            cobertura=round(cobertura(out["respuesta"], p["respuesta"]), 2),
                            seg=round(time.time() - ti, 1))
                fila["etiqueta_auto"] = etiqueta_auto(fila)
                print(f"     {p['id']} {fila['etiqueta_auto']:<20s} ({fila['seg']}s)", flush=True)
            detalle.append(fila)

        nombre = cfg.nombre + (f"__{modo}__{rag.llm.modelo.replace(':', '-')}" if modo else "")
        with open(salida / f"detalle_{nombre}.jsonl", "w", encoding="utf-8") as f:
            for fila in detalle:
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")
        if modo:
            guardar_plantilla_anotacion(detalle, salida / f"anotacion_{nombre}.csv")
        resumenes.append(resumir(cfg, modo, rag, detalle, t_indice, time.time() - t1))
    return resumenes


def guardar_plantilla_anotacion(detalle: list[dict], ruta: Path):
    """CSV para anotar a mano. Etiquetas válidas en `etiqueta_1` / `etiqueta_2`:
    correcta | parcial | incorrecta | alucinacion | abstencion_correcta | abstencion_falsa"""
    cols = ["id", "tipo", "pregunta", "respuesta_esperada", "respuesta", "doc_esperado",
            "docs_en_contexto", "etiqueta_auto", "etiqueta_1", "etiqueta_2", "comentario"]
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for d in detalle:
            w.writerow({**d, "docs_en_contexto": "|".join(d.get("docs_en_contexto", [])),
                        "etiqueta_1": "", "etiqueta_2": "", "comentario": ""})


def resumir(cfg, modo, rag, detalle, t_indice, t_llm) -> dict:
    def media(clave, filtro=lambda d: True):
        vals = [float(d[clave]) for d in detalle if clave in d and filtro(d)]
        return round(sum(vals) / len(vals), 3) if vals else None

    con_resp = lambda d: not d["sin_respuesta"]      # noqa: E731
    sin_resp = lambda d: d["sin_respuesta"]          # noqa: E731
    fila = {
        "config": cfg.nombre, "modo": modo or "-", "modelo": rag.llm.modelo if modo else "-",
        "recuperador": cfg.recuperador, "chunking": cfg.chunking, "k": cfg.k, "prompt": cfg.prompt,
        "n_preguntas": len(detalle), "n_fragmentos": len(rag.fragmentos),
        "hit@1": media("hit1"), "hit@3": media("hit3"), "hit@5": media("hit5"),
        "hit@k": media("hitk"), "MRR": media("rr"),
    }
    if modo:
        for d in detalle:
            for e in ["correcta", "parcial"]:
                d[f"_{e}"] = int(d["etiqueta_auto"] == e)
        fila.update({
            "correcta_auto": media("_correcta", con_resp),
            "parcial_auto": media("_parcial", con_resp),
            "falsa_abst": media("dice_no_se", con_resp),
            "abstencion_ok": media("dice_no_se", sin_resp),
            "alucinacion": (round(1 - media("dice_no_se", sin_resp), 3)
                            if media("dice_no_se", sin_resp) is not None else None),
            "seg_por_pregunta": round(t_llm / max(len(detalle), 1), 1),
        })
    fila["seg_indice"] = round(t_indice, 1)
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--modos", nargs="+", default=["rag"], choices=MODOS)
    ap.add_argument("--modelo", default=None, help="reemplaza el LLM de las configs (ej. gemma3:4b)")
    ap.add_argument("--split", default="test", choices=["test", "dev", "todas"])
    ap.add_argument("--sin-llm", action="store_true", help="evaluar solo la recuperación")
    ap.add_argument("--limite", type=int, default=None, help="usar solo las primeras N preguntas")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--preguntas", default="data/preguntas.csv")
    ap.add_argument("--salida", default="results/corrida")
    args = ap.parse_args()

    preguntas = leer_preguntas(args.preguntas, args.split)[:args.limite]
    print(f"{len(preguntas)} preguntas (split={args.split}), "
          f"{sum(p['sin_respuesta'] for p in preguntas)} sin respuesta en el corpus")
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    resumen = []
    for nombre in args.configs:
        cfg = CONFIGS[nombre]
        if args.modelo:
            cfg = ConfigRAG(**{**cfg.__dict__, "llm": args.modelo})
        print(f"→ {nombre} ...", flush=True)
        for r in evaluar_config(cfg, preguntas, args.modos, not args.sin_llm,
                                args.corpus, args.metadata, salida):
            resumen.append(r)
            print("  ", {k: v for k, v in r.items() if v is not None})

    cols = list(dict.fromkeys(k for r in resumen for k in r))
    with open(salida / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(resumen)

    ver = [c for c in ["config", "modo", "modelo", "hit@1", "hit@3", "hit@5", "MRR", "correcta_auto",
                       "parcial_auto", "falsa_abst", "alucinacion"] if c in cols]
    print("\n" + " | ".join(f"{c:>14s}" for c in ver))
    for r in resumen:
        print(" | ".join(f"{str(r.get(c)) if r.get(c) is not None else '-':>14s}" for c in ver))
    print(f"\nResultados en {salida}/resumen.csv, detalle_*.jsonl y anotacion_*.csv")


if __name__ == "__main__":
    main()
