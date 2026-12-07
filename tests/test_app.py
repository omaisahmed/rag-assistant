from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.ingest import chunk_pages
from app.main import app, get_llm, get_store
from app.store import Store, tokenize

WORDS = ["refund", "holiday", "salary"]


class FakeLLM:
    """Stands in for the real API so tests need no key or network."""
    def embed(self, texts):
        return [[tokenize(t).count(w) + 0.01 for w in WORDS] for t in texts]

    def answer(self, question, chunks):
        return f"{chunks[0]['text']} [1]"


@pytest.fixture
def client():
    store = Store()
    app.dependency_overrides[get_llm] = FakeLLM
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def make_pdf(*pages):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(50, 750, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_chunks_overlap_and_keep_page():
    chunks = chunk_pages(["a b c d e"], "x.pdf", size=3, overlap=1)
    assert [c["text"] for c in chunks] == ["a b c", "c d e"]
    assert {c["page"] for c in chunks} == {1}


def test_upload_ask_cites_correct_page(client):
    pdf = make_pdf("Holiday policy gives 20 days.", "Refund requests take 14 days.")
    for _ in range(2):  # second upload must not duplicate
        assert client.post("/documents", files={"file": ("p.pdf", pdf)}).json()["chunks"] == 2
    body = client.post("/ask", json={"question": "How long does a refund take?"}).json()
    assert body["sources"][0]["page"] == 2
    assert len(body["sources"]) == 2


def test_empty_store_says_dont_know(client):
    assert client.post("/ask", json={"question": "anything?"}).json()["answer"] == "I don't know."


def test_bad_file_rejected(client):
    assert client.post("/documents", files={"file": ("a.pdf", b"nope")}).status_code == 400


def test_page_list_replace_delete(client):
    assert "Document Q&amp;A" in client.get("/").text
    client.post("/documents", files={"file": ("p.pdf", make_pdf("Old holiday text.", "Page two."))})
    client.post("/documents", files={"file": ("p.pdf", make_pdf("New refund text."))})
    assert client.get("/documents").json() == [{"name": "p.pdf", "chunks": 1}]
    assert client.delete("/documents/p.pdf").status_code == 200
    assert client.get("/documents").json() == []
    assert client.delete("/documents/p.pdf").status_code == 404
