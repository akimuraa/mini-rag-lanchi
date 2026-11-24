"""
Tabla de respuestas a partir de los CSV de anotación (results/**/anotacion_*.csv).

Para cada archivo cuenta correctas, parciales, incorrectas, alucinaciones y
abstenciones. Usa `etiqueta_1` si está llena; si no, `etiqueta_auto`.
Si hay dos anotadoras (`etiqueta_1` y `etiqueta_2`), calcula el acuerdo
(porcentaje y kappa de Cohen).

Etiquetas válidas:
  correcta | parcial | incorrecta | alucinacion | abstencion_correcta | abstencion_falsa

Uso:
  python resumir_anotaciones.py                       # todos los results/**/anotacion_*.csv
  python resumir_anotaciones.py results/qwen3/anotacion_v2__rag__qwen3-4b.csv
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ETIQUETAS = ["correcta", "parcial", "incorrecta", "alucinacion", "abstencion_correcta", "abstencion_falsa"]


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[e] * cb[e] for e in set(a) | set(b)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def resumir(ruta: Path) -> dict:
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    finales, pares = [], []
    for r in filas:
        e1, e2 = (r.get("etiqueta_1") or "").strip(), (r.get("etiqueta_2") or "").strip()
        finales.append(e1 or (r.get("etiqueta_auto") or "").strip())
        if e1 and e2:
            pares.append((e1, e2))
    c = Counter(finales)
    nombre = ruta.stem.replace("anotacion_", "")
    out = {"corrida": f"{ruta.parent.name}/{nombre}", "n": len(filas),
           "fuente": "manual" if all((r.get("etiqueta_1") or "").strip() for r in filas) else "auto/mixta"}
    out.update({e: c.get(e, 0) for e in ETIQUETAS})
    otras = set(c) - set(ETIQUETAS)
    if otras:
        out["etiquetas_desconocidas"] = ",".join(sorted(otras))
    if pares:
        out["acuerdo_%"] = round(100 * sum(a == b for a, b in pares) / len(pares), 1)
        out["kappa"] = kappa([a for a, _ in pares], [b for _, b in pares])
    return out


def main():
    rutas = [Path(p) for p in sys.argv[1:]] or sorted(Path("results").rglob("anotacion_*.csv"))
    if not rutas:
        sys.exit("No hay archivos anotacion_*.csv en results/. Corre evaluar.py primero.")
    filas = [resumir(r) for r in rutas]
    cols = list(dict.fromkeys(k for f in filas for k in f))
    salida = Path("results/tabla_respuestas.csv")
    salida.parent.mkdir(exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)
    print(" | ".join(cols))
    for f in filas:
        print(" | ".join(str(f.get(c, "")) for c in cols))
    print(f"\nTabla guardada en {salida}")


if __name__ == "__main__":
    main()
