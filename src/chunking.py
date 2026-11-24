"""
Carga de documentos y estrategias de fragmentación (chunking).

- cargar_corpus: lee data/corpus/doc_XX.txt y toma el título desde
  data/metadata.csv (columna `titulo`).
- chunk_caracteres: ventana fija de N caracteres (lo que hace la v0). Corta
  palabras y oraciones por la mitad.
- chunk_oraciones: agrupa oraciones completas hasta ~N caracteres, con
  solapamiento de `solape` oraciones entre fragmentos consecutivos. Además
  antepone el título del documento a cada fragmento para que un fragmento
  como "El plazo es de 15 días hábiles" conserve de qué trámite habla.
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Fragmento:
    texto: str      # texto que se indexa / se pasa al LLM
    doc_id: str     # id del documento de origen (doc_01, doc_02, ...)
    titulo: str     # título del documento
    pos: int        # posición del fragmento dentro del documento


def leer_metadata(ruta: str = "data/metadata.csv") -> dict[str, dict]:
    ruta = Path(ruta)
    if not ruta.exists():
        return {}
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return {fila["id"].strip(): fila for fila in csv.DictReader(f) if fila.get("id")}


def doc_id_de(nombre_archivo: str) -> str:
    """'doc_07.txt' -> 'doc_07'; 'doc_7_afiliacion.txt' -> 'doc_07'."""
    m = re.match(r"doc_?(\d+)", nombre_archivo, flags=re.IGNORECASE)
    return f"doc_{int(m.group(1)):02d}" if m else Path(nombre_archivo).stem


def cargar_corpus(carpeta: str = "data/corpus", metadata: str = "data/metadata.csv") -> list[dict]:
    carpeta = Path(carpeta)
    meta = leer_metadata(metadata)
    docs = []
    for path in sorted(carpeta.glob("*.txt")):
        texto = path.read_text(encoding="utf-8", errors="ignore").strip()
        doc_id = doc_id_de(path.name)
        titulo = meta.get(doc_id, {}).get("titulo", "").strip()
        if not titulo:  # sin metadata: la primera línea hace de título
            titulo = texto.partition("\n")[0].strip()[:120]
        docs.append({"id": doc_id, "titulo": titulo, "texto": texto})
    if not docs:
        raise FileNotFoundError(
            f"No hay .txt en {carpeta}. Ejecuta primero: python descargar_corpus.py")
    return docs


def chunk_caracteres(docs: list[dict], tam: int = 500, **_) -> list[Fragmento]:
    frags = []
    for d in docs:
        texto = d["texto"]
        for j, i in enumerate(range(0, len(texto), tam)):
            frags.append(Fragmento(texto[i:i + tam], d["id"], d["titulo"], j))
    return frags


_FIN_ORACION = re.compile(r"(?<=[.!?:;])\s+(?=[A-ZÁÉÍÓÚÑ¿¡0-9•\-])")


def _oraciones(texto: str) -> list[str]:
    oraciones = []
    for parrafo in re.split(r"\n+", texto):
        parrafo = parrafo.strip()
        if not parrafo:
            continue
        oraciones.extend(s.strip() for s in _FIN_ORACION.split(parrafo) if s.strip())
    return oraciones


def chunk_oraciones(docs: list[dict], tam: int = 600, solape: int = 1,
                    con_titulo: bool = True, **_) -> list[Fragmento]:
    frags = []
    for d in docs:
        ors = _oraciones(d["texto"])
        actual, largo, pos = [], 0, 0
        for o in ors:
            if actual and largo + len(o) > tam:
                frags.append(_crear(actual, d, pos, con_titulo))
                pos += 1
                actual = actual[-solape:] if solape else []
                largo = sum(len(x) + 1 for x in actual)
            actual.append(o)
            largo += len(o) + 1
        if actual:
            frags.append(_crear(actual, d, pos, con_titulo))
    return frags


def _crear(oraciones, d, pos, con_titulo) -> Fragmento:
    texto = " ".join(oraciones)
    if con_titulo:
        texto = f"[{d['titulo']}] {texto}"
    return Fragmento(texto, d["id"], d["titulo"], pos)


ESTRATEGIAS = {"caracteres": chunk_caracteres, "oraciones": chunk_oraciones}


def fragmentar(docs, estrategia: str = "oraciones", **kwargs) -> list[Fragmento]:
    return ESTRATEGIAS[estrategia](docs, **kwargs)
