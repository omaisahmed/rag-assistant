"""Hybrid retrieval: Qdrant vector search + BM25 keyword search, merged by rank fusion."""
import math
import re
import uuid
from collections import Counter

from qdrant_client import QdrantClient, models

COLLECTION = "chunks"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    tokens = [Counter(tokenize(d)) for d in docs]
    average = sum(sum(t.values()) for t in tokens) / max(len(docs), 1) or 1
    scores = [0.0] * len(docs)
    for term in set(tokenize(query)):
        found = sum(term in t for t in tokens)
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for i, t in enumerate(tokens):
            tf = t[term]
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * sum(t.values()) / average))
    return scores


class Store:
    def __init__(self, path: str | None = None):
        self.db = QdrantClient(path=path) if path else QdrantClient(":memory:")

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        if not self.db.collection_exists(COLLECTION):
            self.db.create_collection(COLLECTION, vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE))
        # Deterministic IDs: re-uploading the same file does not create duplicates.
        self.db.upsert(COLLECTION, points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}|{c['page']}|{c['text']}")),
                vector=v, payload=c)
            for c, v in zip(chunks, vectors)])

    def _all(self):
        points, offset = [], None
        while True:
            batch, offset = self.db.scroll(COLLECTION, limit=256, offset=offset)
            points.extend(batch)
            if offset is None:
                return points

    def search(self, query: str, vector: list[float], k: int = 4) -> list[dict]:
        if not self.db.collection_exists(COLLECTION):
            return []
        points = self._all()
        payloads = {p.id: p.payload for p in points}
        dense = [p.id for p in self.db.query_points(COLLECTION, query=vector, limit=20).points]
        scores = bm25(query, [p.payload["text"] for p in points])
        sparse = [p.id for s, p in sorted(zip(scores, points), key=lambda x: -x[0]) if s > 0][:20]
        fused = Counter()
        for ranking in (dense, sparse):
            for rank, pid in enumerate(ranking):
                fused[pid] += 1 / (60 + rank)
        return [payloads[pid] for pid, _ in fused.most_common(k)]

    def documents(self) -> list[dict]:
        if not self.db.collection_exists(COLLECTION):
            return []
        counts = Counter(p.payload["source"] for p in self._all())
        return [{"name": name, "chunks": n} for name, n in sorted(counts.items())]

    def delete(self, source: str) -> bool:
        ids = [] if not self.db.collection_exists(COLLECTION) else \
            [p.id for p in self._all() if p.payload["source"] == source]
        if ids:
            self.db.delete(COLLECTION, points_selector=models.PointIdsList(points=ids))
        return bool(ids)
