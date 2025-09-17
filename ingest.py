import os
import json
from pathlib import Path
from pypdf import PdfReader
from docx import Document as DocxDocument
import fitz  # PyMuPDF
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai

load_dotenv()

DATA_DIR = "data"
FAISS_INDEX_FILE = "faiss.index"
META_FILE = "metadatas.json"
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
BATCH_SIZE = 16

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    start = 0
    L = len(text)
    while start < L:
        end = min(start + size, L)
        chunk = text[start:end].strip()
        if chunk:
            yield chunk
        start = end - overlap if end - overlap > start else end

def read_docx(path: str) -> str:
    try:
        doc = DocxDocument(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        return "\n".join(parts)
    except Exception as e:
        print(f"⚠️ Error reading DOCX {path}: {e}")
        return ""

def read_pdf_texts_pymupdf(path: str):
    with fitz.open(path) as pdf:
        for i, page in enumerate(pdf):
            text = (page.get_text("text") or "").strip()
            yield i, text

def read_pdf_texts_pypdf(path: str):
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        yield i, text

def stream_documents():
    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            path = os.path.join(root, fn)
            ext = Path(fn).suffix.lower()
            try:
                if ext in [".txt", ".md"]:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    for i, chunk in enumerate(chunk_text(text)):
                        yield {"source": path, "text": chunk, "chunk_index": i}

                elif ext == ".docx":
                    text = read_docx(path)
                    for i, chunk in enumerate(chunk_text(text)):
                        yield {"source": path, "text": chunk, "chunk_index": i}

                elif ext == ".pdf":
                    # try PyMuPDF first
                    try:
                        for page_i, page_text in read_pdf_texts_pymupdf(path):
                            for i, chunk in enumerate(chunk_text(page_text)):
                                yield {
                                    "source": f"{path}#page{page_i}",
                                    "text": chunk,
                                    "chunk_index": i,
                                }
                    except Exception:
                        # fallback to pypdf
                        for page_i, page_text in read_pdf_texts_pypdf(path):
                            for i, chunk in enumerate(chunk_text(page_text)):
                                yield {
                                    "source": f"{path}#page{page_i}",
                                    "text": chunk,
                                    "chunk_index": i,
                                }
            except Exception as e:
                print(f"⚠️ Error reading {path}: {e}")

def embed_batch(texts):
    resp = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    vecs = [np.array(e.values, dtype="float32") for e in resp.embeddings]
    return np.vstack(vecs)

def main():
    assert os.getenv("GOOGLE_API_KEY"), "GOOGLE_API_KEY not set"

    metadatas, texts = [], []
    index = None
    buf_texts, buf_meta = [], []

    for item in stream_documents():
        buf_texts.append(item["text"])
        buf_meta.append({"source": item["source"], "chunk_index": item["chunk_index"]})
        if len(buf_texts) >= BATCH_SIZE:
            embs = embed_batch(buf_texts)
            faiss.normalize_L2(embs)
            if index is None:
                index = faiss.IndexFlatIP(embs.shape[1])
            index.add(embs)
            metadatas.extend(buf_meta)
            texts.extend(buf_texts)
            buf_texts, buf_meta = [], []

    if buf_texts:
        embs = embed_batch(buf_texts)
        faiss.normalize_L2(embs)
        if index is None:
            index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        metadatas.extend(buf_meta)
        texts.extend(buf_texts)

    faiss.write_index(index, FAISS_INDEX_FILE)
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump({"metadatas": metadatas, "texts": texts}, f, ensure_ascii=False, indent=2)
    print(f"✅ Wrote {FAISS_INDEX_FILE} + {META_FILE} ({len(texts)} chunks)")

if __name__ == "__main__":
    main()
