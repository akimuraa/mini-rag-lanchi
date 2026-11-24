"""
Recuperadores. Todos exponen .buscar(pregunta, k) -> list[(indice_fragmento, score)].

- TfidfRetriever : bolsa de palabras ponderada (baseline clásico del curso).
- BM25Retriever  : TF-IDF con saturación de frecuencia y normalización por largo.
- DenseRetriever : embeddings de sentence-transformers + similitud coseno.
- HybridRetriever: fusión por rango recíproco (RRF) de un léxico + uno denso.
"""
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS_ES = set("""
a al algo algunas algunos ante antes como con contra cual cuales cuando de del desde donde
dos e el ella ellas ellos en entre era es esa esas ese eso esos esta estas este esto estos
fue fueron ha han hasta hay la las le les lo los mas me mi muy no nos o otra otro para pero
por que quien se ser si sin sobre su sus tambien te tiene un una uno unos y ya cual cuál qué
cómo dónde cuándo quién cuántos cuantos tiene tienen se llama nombre
""".split())


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes (Fonasa -> fonasa, Isapre -> isapre, garantía -> garantia)."""
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


STOPWORDS_ES = {normalizar(w) for w in STOPWORDS_ES}


def tokenizar(texto: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalizar(texto))
    return [t for t in tokens if t not in STOPWORDS_ES and len(t) > 1]


class TfidfRetriever:
    nombre = "tfidf"

    def __init__(self, textos: list[str]):
        self.vec = TfidfVectorizer(tokenizer=tokenizar, lowercase=False,
                                   token_pattern=None, ngram_range=(1, 2),
                                   sublinear_tf=True, min_df=1)
        self.matriz = self.vec.fit_transform(textos)

    def buscar(self, pregunta: str, k: int = 5):
        q = self.vec.transform([pregunta])
        sims = (self.matriz @ q.T).toarray().ravel()   # filas ya normalizadas L2
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]


class BM25Retriever:
    nombre = "bm25"

    def __init__(self, textos: list[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenizar(t) for t in textos], k1=k1, b=b)

    def buscar(self, pregunta: str, k: int = 5):
        scores = self.bm25.get_scores(tokenizar(pregunta))
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx]


class DenseRetriever:
    nombre = "dense"

    def __init__(self, textos: list[str],
                 modelo: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        self.modelo_nombre = modelo
        self.modelo = SentenceTransformer(modelo)
        # Los modelos E5 requieren prefijos "query: " / "passage: "
        self.e5 = "e5" in modelo.lower()
        pref = "passage: " if self.e5 else ""
        self.emb = self.modelo.encode([pref + t for t in textos], batch_size=32,
                                      normalize_embeddings=True, show_progress_bar=False)

    def buscar(self, pregunta: str, k: int = 5):
        pref = "query: " if self.e5 else ""
        q = self.modelo.encode([pref + pregunta], normalize_embeddings=True)[0]
        sims = self.emb @ q
        idx = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idx]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (c + rango_r(d))."""
    nombre = "hybrid"

    def __init__(self, retrievers: list, c: int = 60, profundidad: int = 50):
        self.retrievers, self.c, self.profundidad = retrievers, c, profundidad

    def buscar(self, pregunta: str, k: int = 5):
        scores = {}
        profundidad = max(self.profundidad, k)   # el modo oráculo pide rankings completos
        for r in self.retrievers:
            for rango, (i, _) in enumerate(r.buscar(pregunta, profundidad)):
                scores[i] = scores.get(i, 0.0) + 1.0 / (self.c + rango + 1)
        orden = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(i, s) for i, s in orden]


def construir(tipo: str, textos: list[str], modelo_denso: str | None = None):
    kw = {"modelo": modelo_denso} if modelo_denso else {}
    if tipo == "tfidf":
        return TfidfRetriever(textos)
    if tipo == "bm25":
        return BM25Retriever(textos)
    if tipo == "dense":
        return DenseRetriever(textos, **kw)
    if tipo == "hybrid":
        return HybridRetriever([BM25Retriever(textos), DenseRetriever(textos, **kw)])
    raise ValueError(f"Recuperador desconocido: {tipo}")
