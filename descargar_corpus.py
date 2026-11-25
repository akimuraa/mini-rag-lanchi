"""
Arma el corpus en data/corpus/doc_XX.txt a partir de data/metadata.csv.

Para cada documento, en este orden:
  1. Si ya existe data/corpus/doc_XX.txt, no hace nada.
  2. Si hay un archivo original en data/ (o subcarpetas) cuyo nombre empieza con
     doc_XX (.pdf, .html, .htm, .txt, .md), lo convierte a texto.
  3. Si no, lo descarga desde `url_descarga` y lo convierte.

Al final lista los documentos que no se pudieron obtener (por ejemplo, Fonasa
bloquea las descargas automáticas): esos hay que guardarlos a mano desde el
navegador como data/corpus/doc_XX.txt (o el PDF/HTML como data/raw/doc_XX.pdf)
y volver a correr este script.

Uso:
    python descargar_corpus.py
"""
from __future__ import annotations  # para que funcione también con Python 3.9 (Mac)

import csv
import io
import re
import sys
import time
from pathlib import Path

import requests

META = Path("data/metadata.csv")
SALIDA = Path("data/corpus")
HEADERS = {"User-Agent": "Mozilla/5.0 (MiniRAG proyecto academico UAI)"}
EXT_ORIGINALES = (".pdf", ".html", ".htm", ".txt", ".md")


def html_a_texto(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "aside", "svg"]):
        tag.decompose()
    cuerpo = soup.find("main") or soup.find("article") or soup.body or soup
    return cuerpo.get_text("\n")


def pdf_a_texto(datos: bytes) -> str:
    from pypdf import PdfReader
    lector = PdfReader(io.BytesIO(datos))
    return "\n".join(p.extract_text() or "" for p in lector.pages)


def limpiar(texto: str) -> str:
    lineas = [re.sub(r"[ \t\xa0]+", " ", l).strip() for l in texto.splitlines()]
    texto = "\n".join(lineas)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def convertir(datos: bytes, ext_o_tipo: str) -> str:
    if "pdf" in ext_o_tipo or datos[:4] == b"%PDF":
        return pdf_a_texto(datos)
    texto = datos.decode("utf-8", errors="ignore")
    if "htm" in ext_o_tipo or "<html" in texto[:2000].lower():
        return html_a_texto(texto)
    return texto


def buscar_original(doc_id: str) -> Path | None:
    num = int(doc_id.split("_")[1])
    patron = re.compile(rf"^doc_?0*{num}(\D|$)", re.IGNORECASE)
    for p in sorted(Path("data").rglob("*")):
        if p.is_file() and p.parent != SALIDA and p.suffix.lower() in EXT_ORIGINALES \
                and patron.match(p.name):
            return p
    return None


def descargar(url: str) -> tuple[bytes, str]:
    r = requests.get(url, headers=HEADERS, timeout=40)
    r.raise_for_status()
    return r.content, r.headers.get("Content-Type", "").lower()


def main():
    if not META.exists():
        sys.exit(f"No existe {META}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    with open(META, encoding="utf-8-sig", newline="") as f:
        filas = [r for r in csv.DictReader(f) if r.get("id")]

    fallidos = []
    for r in filas:
        doc_id, titulo = r["id"].strip(), r["titulo"].strip()
        destino = SALIDA / f"{doc_id}.txt"
        if destino.exists() and destino.stat().st_size > 200:
            print(f"[ya está ] {doc_id}  {titulo[:60]}")
            continue
        try:
            original = buscar_original(doc_id)
            if original:
                texto, origen = convertir(original.read_bytes(), original.suffix.lower()), str(original)
            else:
                url = (r.get("url_descarga") or r.get("url") or "").strip()
                datos, tipo = descargar(url)
                texto, origen = convertir(datos, tipo or url.lower()), "descarga"
                time.sleep(1)
            texto = limpiar(texto)
            if len(texto.split()) < 80:
                raise ValueError(f"texto muy corto ({len(texto.split())} palabras): ¿página bloqueada?")
            destino.write_text(f"{titulo}\n\n{texto}\n", encoding="utf-8")
            print(f"[OK {origen[:8]:8s}] {doc_id}  {titulo[:60]}  ({len(texto.split())} palabras)")
        except Exception as e:  # noqa: BLE001
            fallidos.append((doc_id, titulo, r.get("url", ""), str(e)[:100]))
            print(f"[FALLÓ   ] {doc_id}  {titulo[:60]}  → {str(e)[:100]}")

    n = len(list(SALIDA.glob("doc_*.txt")))
    print(f"\n{n}/{len(filas)} documentos en {SALIDA}/")
    if fallidos:
        print("\nGuardar a mano (abrir la URL en el navegador, copiar el texto principal en "
              "data/corpus/<id>.txt) y volver a correr este script:")
        for doc_id, titulo, url, _ in fallidos:
            print(f"  {doc_id}  {titulo[:50]}\n         {url}")
    print("\nRevisa a mano 2 o 3 archivos: los menús y pies de página que queden "
          "se pueden borrar (no afectan mucho, pero ensucian los fragmentos).")


if __name__ == "__main__":
    main()
