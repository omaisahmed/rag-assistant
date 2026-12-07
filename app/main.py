from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from openai import APIError
from pydantic import BaseModel, Field

from . import config
from .ingest import chunk_pages, extract_pages
from .llm import LLM
from .store import Store

app = FastAPI(title="Document Q&A Assistant")
PAGE = Path(__file__).parent / "static" / "index.html"


@lru_cache
def get_llm() -> LLM:
    return LLM()


@lru_cache
def get_store() -> Store:
    return Store(config.DATA_PATH)


@app.exception_handler(APIError)
def provider_error(request, error: APIError):
    status = getattr(error, "status_code", None)
    message = {429: "The model's usage limit was reached. Wait a minute and try again.",
               401: "The API key was rejected. Check LLM_API_KEY in .env.",
               404: "Model not found. Check the model names in .env."}.get(
        status, "The model service did not respond. Check the terminal and your .env settings.")
    return JSONResponse({"detail": message}, status_code=502)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PAGE)


@app.get("/documents")
def documents(store=Depends(get_store)):
    return store.documents()


@app.delete("/documents/{name:path}")
def remove(name: str, store=Depends(get_store)):
    if not store.delete(name):
        raise HTTPException(404, "Document not found")
    return {"deleted": name}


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
    vectors = llm.embed([c["text"] for c in chunks])
    store.delete(file.filename)  # a new version replaces the old one
    store.add(chunks, vectors)
    return {"file": file.filename, "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question, llm=Depends(get_llm), store=Depends(get_store)):
    chunks = store.search(body.question, llm.embed([body.question])[0])
    if not chunks:
        return {"answer": "I don't know.", "sources": []}
    return {
        "answer": llm.answer(body.question, chunks),
        "sources": [{"id": i, "file": c["source"], "page": c["page"], "text": c["text"]}
                    for i, c in enumerate(chunks, 1)],
    }
