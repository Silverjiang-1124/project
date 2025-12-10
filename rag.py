import os
import re
from io import BytesIO

import docx
import faiss
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from sentence_transformers import SentenceTransformer

from database import SessionLocal, Document, Chunk

_embedding_model = None
_embedding_failed = False
_FALLBACK_DIM = 256


def get_embedding_model():
    """
    Try to load the SentenceTransformer model. If it fails (e.g., offline),
    remember the failure and return None so we can fall back to a lightweight
    hash-based embedding.
    """
    global _embedding_model, _embedding_failed

    if _embedding_failed:
        return None

    if _embedding_model is not None:
        return _embedding_model

    model_name = os.getenv(
        "SENTENCE_EMBED_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    try:
        _embedding_model = SentenceTransformer(model_name)
    except Exception as exc:
        _embedding_failed = True
        print(
            f"[rag] Warning: failed to load embedding model '{model_name}' "
            f"({exc}). Falling back to hash-based embeddings."
        )
        return None

    return _embedding_model


def _hash_embedding(text: str, dim: int = _FALLBACK_DIM) -> np.ndarray:
    """
    Lightweight, offline-safe embedding using hashing over tokens/characters.
    Not semantically strong but keeps RAG functional without downloads.
    """
    vec = np.zeros(dim, dtype="float32")
    tokens = re.findall(r"\w+", text.lower()) or list(text)
    for tok in tokens:
        bucket = hash(tok) % dim
        vec[bucket] += 1.0
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def embed_texts(texts):
    model = get_embedding_model()
    if model is None:
        return np.vstack([_hash_embedding(t) for t in texts])

    vecs = model.encode(texts, convert_to_numpy=True)
    return vecs.astype("float32")


# -----------------------------------------------------
# 文档文本提取
# -----------------------------------------------------

def extract_doc(file_bytes, ext):
    if ext == ".docx":
        doc = docx.Document(BytesIO(file_bytes))
        return "\n".join([p.text for p in doc.paragraphs])

    if ext == ".pptx":
        prs = Presentation(BytesIO(file_bytes))
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    t = shape.text.strip()
                    if t:
                        texts.append(t)
        return "\n".join(texts)

    if ext in [".xlsx", ".xls"]:
        xls = pd.ExcelFile(BytesIO(file_bytes))
        out = []
        for sheet in xls.sheet_names:
            df = xls.parse(sheet).fillna("")
            out.extend(df.astype(str).values.flatten().tolist())
        return "\n".join(out)

    if ext == ".txt":
        try:
            return file_bytes.decode("utf-8")
        except:
            return file_bytes.decode("gbk", errors="ignore")

    return ""


# -----------------------------------------------------
# 图片 OCR：从 docx/pptx 中提取图片并识别
# -----------------------------------------------------

def _extract_pptx_images(file_bytes):
    prs = Presentation(BytesIO(file_bytes))
    imgs = []
    for slide in prs.slides:
        for shape in slide.shapes:
            try:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    imgs.append(shape.image.blob)
            except:
                pass
    return imgs


def _extract_docx_images(file_bytes):
    document = docx.Document(BytesIO(file_bytes))
    imgs = []
    for rel in document.part.rels.values():
        if "image" in rel.reltype:
            try:
                imgs.append(rel.target_part.blob)
            except:
                pass
    return imgs


def ocr_office_images(file_bytes, ext, llm, vision_model):
    if vision_model is None:
        return ""

    if ext == ".pptx":
        images = _extract_pptx_images(file_bytes)
    elif ext == ".docx":
        images = _extract_docx_images(file_bytes)
    else:
        images = []

    results = []
    for img in images:
        try:
            txt = llm.chat_with_image(
                model=vision_model,
                prompt="识别此图片内容，并尽量提取其中的文字。",
                image_bytes=img,
            )
            results.append(txt)
        except:
            pass

    return "\n".join(results)


# -----------------------------------------------------
# 文本分块
# -----------------------------------------------------

def chunk_text(text, size=500, overlap=100):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
        if start < 0:
            start = 0
    return out


# -----------------------------------------------------
# ingest_file：写入数据库
# -----------------------------------------------------

def ingest_file(filename, ext, file_bytes, extra_text=""):
    session = SessionLocal()

    text = extract_doc(file_bytes, ext)
    if extra_text:
        text = text + "\n" + extra_text

    if not text.strip():
        session.close()
        return 0

    chunks = chunk_text(text)
    vecs = embed_texts(chunks)

    doc = Document(filename=filename, filetype=ext)
    session.add(doc)
    session.flush()

    for c, v in zip(chunks, vecs):
        session.add(Chunk(
            document_id=doc.id,
            content=c,
            embedding=v.tobytes()
        ))

    session.commit()
    session.close()

    return len(chunks)


# -----------------------------------------------------
# 检索（RAG）
# -----------------------------------------------------

def search(query, top_k=5):
    session = SessionLocal()
    chunks = session.query(Chunk).all()

    if not chunks:
        session.close()
        return []

    mat = np.vstack([
        np.frombuffer(c.embedding, dtype="float32")
        for c in chunks
    ])

    faiss.normalize_L2(mat)

    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)

    qvec = embed_texts([query])
    faiss.normalize_L2(qvec)

    D, I = index.search(qvec, top_k)

    result = [chunks[i] for i in I[0]]
    session.close()
    return result
