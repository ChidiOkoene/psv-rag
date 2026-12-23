#!/usr/bin/env python3
"""Chunk 50 papers, embed with BAAI/bge-small-en-v1.5, and index into local Qdrant."""
import json
import re
import time
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
QDRANT_PATH = DATA_DIR / "qdrant_db"
COLLECTION_NAME = "psv_rag_papers"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

def chunk_text(text: str, max_words: int = 160, overlap: int = 35):
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + max_words])
        if len(chunk.strip()) >= 60:
            chunks.append(chunk)
        if i + max_words >= len(words):
            break
        i += max_words - overlap
    return chunks

def main():
    t0 = time.perf_counter()
    papers = [json.loads(line) for line in (DATA_DIR / "papers.jsonl").read_text().splitlines() if line.strip()]
    print(f"Loaded {len(papers)} papers.")

    records = []
    for p in papers:
        # Abstract chunk(s)
        abs_chunks = chunk_text(p["abstract"], max_words=170, overlap=30)
        for idx, c in enumerate(abs_chunks):
            records.append({
                "paper_id": p["id"],
                "title": p["title"],
                "domain": p["domain"],
                "year": p["year"],
                "source": p["source"],
                "source_url": p["source_url"],
                "trust_score": p["trust_score"],
                "section": "abstract",
                "chunk_idx": idx,
                "text": f"{p['title']} ({p['year']}). {c}",
            })
        # Full text chunks (limit to first ~12 chunks per paper so index stays tight & fast)
        if p.get("full_text"):
            ft_chunks = chunk_text(p["full_text"], max_words=160, overlap=35)[:12]
            for idx, c in enumerate(ft_chunks):
                records.append({
                    "paper_id": p["id"],
                    "title": p["title"],
                    "domain": p["domain"],
                    "year": p["year"],
                    "source": p["source"],
                    "source_url": p["source_url"],
                    "trust_score": p["trust_score"],
                    "section": "body",
                    "chunk_idx": idx,
                    "text": f"{p['title']} ({p['year']}). {c}",
                })

    print(f"Created {len(records)} chunks across {len(papers)} papers.")
    print(f"Loading embedding model {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    texts = [r["text"] for r in records]
    t_emb = time.perf_counter()
    embeddings = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    print(f"Encoded {len(texts)} chunks in {time.perf_counter() - t_emb:.2f}s (dim={embeddings.shape[1]}).")

    if QDRANT_PATH.exists():
        import shutil
        shutil.rmtree(QDRANT_PATH)
    client = QdrantClient(path=str(QDRANT_PATH))
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=int(embeddings.shape[1]), distance=Distance.COSINE),
    )
    points = [
        PointStruct(id=i, vector=embeddings[i].tolist(), payload=records[i])
        for i in range(len(records))
    ]
    # Upsert in batches
    for start in range(0, len(points), 128):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start:start + 128])
    info = client.get_collection(COLLECTION_NAME)
    print(f"Qdrant collection '{COLLECTION_NAME}' ready with {info.points_count} points in {time.perf_counter() - t0:.2f}s.")
    client.close()

if __name__ == "__main__":
    main()
