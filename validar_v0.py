"""Compara la v0 original (v0_crudo/rag_crudo.py) con su réplica en evaluar.py (config "v0")."""
import sys

from evaluar import leer_preguntas
from v0_crudo import rag_crudo  # al importarse, la v0 lee data/corpus, corta y calcula embeddings

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
rr, h3 = [], []
for p in leer_preguntas("data/preguntas.csv", split):
    if not p["docs"]:  # las preguntas sin respuesta no entran
        continue
    docs = [fuente.removesuffix(".txt") for _, fuente in rag_crudo.retrieve(p["pregunta"], 10)]
    rango = next((i + 1 for i, d in enumerate(docs) if d in p["docs"]), None)
    rr.append(1 / rango if rango else 0.0)
    h3.append(int(bool(rango) and rango <= 3))
print(f"v0 original en {split}: hit@3 = {sum(h3) / len(h3):.3f}   MRR = {sum(rr) / len(rr):.3f}   (n={len(rr)})")