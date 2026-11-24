"""
Pipeline RAG configurable: corpus -> fragmentos -> recuperador -> LLM.

Tres modos de generación (para separar errores de recuperación y de generación):
- "rag"     : el sistema normal; el LLM recibe los k fragmentos recuperados.
- "closed"  : closed-book; el LLM responde sin fragmentos (línea base).
- "oraculo" : el LLM recibe los k mejores fragmentos, pero SOLO del documento
              correcto (doc_esperado). Simula una recuperación perfecta: es el
              techo de lo que puede lograr la generación con este prompt.
              En preguntas sin respuesta (sin doc_esperado) se usa la
              recuperación normal.
"""
from dataclasses import dataclass, field

from .chunking import cargar_corpus, fragmentar
from .generator import OllamaLLM, construir_mensajes
from .retrievers import construir

MODOS = ["rag", "closed", "oraculo"]


@dataclass
class ConfigRAG:
    nombre: str = "v2"
    chunking: str = "oraciones"          # "caracteres" | "oraciones"
    tam_chunk: int = 600
    solape: int = 1
    con_titulo: bool = True
    recuperador: str = "hybrid"          # "tfidf" | "bm25" | "dense" | "hybrid"
    modelo_denso: str | None = None      # None -> multilingüe por defecto
    k: int = 4
    prompt: str = "equilibrado"          # "basico" | "estricto" | "equilibrado"
    llm: str = "qwen3:4b"
    extra: dict = field(default_factory=dict)


class RAG:
    def __init__(self, cfg: ConfigRAG, corpus_dir: str = "data/corpus",
                 metadata: str = "data/metadata.csv", llm: OllamaLLM | None = None):
        self.cfg = cfg
        self.docs = cargar_corpus(corpus_dir, metadata)
        self.fragmentos = fragmentar(self.docs, cfg.chunking, tam=cfg.tam_chunk,
                                     solape=cfg.solape, con_titulo=cfg.con_titulo)
        self.recuperador = construir(cfg.recuperador, [f.texto for f in self.fragmentos],
                                     cfg.modelo_denso)
        self.llm = llm  # se crea perezosamente (permite evaluar solo recuperación)

    def recuperar(self, pregunta: str, k: int | None = None, solo_docs: list[str] | None = None):
        k = k or self.cfg.k
        if not solo_docs:
            return [(self.fragmentos[i], s) for i, s in self.recuperador.buscar(pregunta, k)]
        # oráculo: ranking completo, filtrado a los documentos correctos
        ranking = self.recuperador.buscar(pregunta, len(self.fragmentos))
        elegidos = [(self.fragmentos[i], s) for i, s in ranking
                    if self.fragmentos[i].doc_id in solo_docs]
        return elegidos[:k]

    def responder(self, pregunta: str, modo: str = "rag", docs_correctos: list[str] | None = None) -> dict:
        if self.llm is None:
            self.llm = OllamaLLM(self.cfg.llm)
        if modo == "closed":
            recuperados = []
            mensajes = construir_mensajes(pregunta, [], "closed")
        else:
            solo = docs_correctos if modo == "oraculo" else None
            recuperados = self.recuperar(pregunta, solo_docs=solo)
            mensajes = construir_mensajes(pregunta, [f for f, _ in recuperados], self.cfg.prompt)
        respuesta = self.llm.generar(mensajes)
        return {
            "pregunta": pregunta,
            "modo": modo,
            "respuesta": respuesta,
            "fuentes": [{"doc": f.doc_id, "titulo": f.titulo, "score": round(s, 4)}
                        for f, s in recuperados],
        }
