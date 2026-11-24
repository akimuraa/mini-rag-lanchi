"""
Interfaz de terminal del Mini-RAG (versión mejorada).

Uso:
    python chat.py                          # config v2 (híbrido + prompt equilibrado)
    python chat.py --config v1_bm25         # cualquier config de evaluar.py
    python chat.py --modelo gemma3:4b       # otro LLM
"""
import argparse

from evaluar import CONFIGS
from src.rag import RAG, ConfigRAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="v2", choices=list(CONFIGS))
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--corpus", default="data/corpus")
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    if args.modelo:
        cfg = ConfigRAG(**{**cfg.__dict__, "llm": args.modelo})
    rag = RAG(cfg, args.corpus)
    print(f"Mini-RAG salud [{args.config} · {cfg.llm}] · {len(rag.docs)} documentos · "
          f"{len(rag.fragmentos)} fragmentos")
    print("Escribe 'salir' para terminar.\n")
    while True:
        try:
            q = input("Pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() == "salir":
            break
        out = rag.responder(q)
        print(f"\n{out['respuesta']}\n")
        print("Fuentes:")
        for n, f in enumerate(out["fuentes"], 1):
            print(f"  [{n}] {f['doc']} · {f['titulo']}  (score={f['score']})")
        print()


if __name__ == "__main__":
    main()
