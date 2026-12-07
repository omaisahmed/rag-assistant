from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import config
from .ingest import chunk_pages, extract_pages
from .llm import LLM
from .store import Store

app = FastAPI(title="Document Q&A Assistant")


@lru_cache
def get_llm() -> LLM:
    return LLM()


@lru_cache
def get_store() -> Store:
    return Store(config.DATA_PATH)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/documents")
def upload(file: UploadFile, llm=Depends(get_llm), store=Depends(get_store)):
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    try:
        pages = extract_pages(data)
    except Exception:
        raise HTTPException(400, "Not a readable PDF")
    chunks = chunk_pages(pages, file.filename)
    if not chunks:
        raise HTTPException(400, "No text found (scanned PDFs need OCR)")
    store.add(chunks, llm.embed([c["text"] for c in chunks]))
    return {"file": file.filename, "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question, llm=Depends(get_llm), store=Depends(get_store)):
    chunks = store.search(body.question, llm.embed([body.question])[0])
    if not chunks:
        return {"answer": "I don't know.", "sources": []}
    return {
        "answer": llm.answer(body.question, chunks),
        "sources": [{"id": i, "file": c["source"], "page": c["page"], "text": c["text"][:200]}
                    for i, c in enumerate(chunks, 1)],
    }
