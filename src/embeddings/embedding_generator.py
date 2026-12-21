from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
import json
import hashlib

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "processed_data"
INPUT_FILE = DATA_DIR / "chunks.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with INPUT_FILE.open("r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file]

texts = [chunk["content"] for chunk in chunks]
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

if not chunks or len(chunk_ids) != len(set(chunk_ids)):
    raise ValueError("Empty dataset or duplicate chunk IDs")

print("Device:", DEVICE)
print("Total chunks:", len(chunks))

model = SentenceTransformer(MODEL_NAME, device=DEVICE)

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype(np.float32)

if embeddings.shape != (len(chunks), 384):
    raise ValueError("Unexpected embedding shape")

if not np.isfinite(embeddings).all():
    raise ValueError("Invalid embedding values")

np.save(DATA_DIR / "embeddings.npy", embeddings)

metadata = {
    "model": MODEL_NAME,
    "shape": list(embeddings.shape),
    "dataset_hash": hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
    "chunk_ids": chunk_ids
}

with (DATA_DIR / "embedding_metadata.json").open("w", encoding="utf-8") as file:
    json.dump(metadata, file)

print("Embedding shape:", embeddings.shape)
print("Embedding generation completed")