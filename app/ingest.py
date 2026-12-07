from io import BytesIO

from pypdf import PdfReader


def extract_pages(data: bytes) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages]


def chunk_pages(pages: list[str], source: str, size: int = 180, overlap: int = 40) -> list[dict]:
    """Split each page into overlapping word windows, keeping the page number for citations."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    chunks = []
    for number, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"source": source, "page": number,
                           "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    return chunks
