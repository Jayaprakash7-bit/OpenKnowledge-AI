from pathlib import Path
import numpy as np
import faiss
import json
import hashlib

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "processed_data"
VECTOR_DIR = BASE_DIR / "vector_store"

VECTOR_DIR.mkdir(exist_ok=True)

embeddings = np.load(
    DATA_DIR / "embeddings.npy",
    allow_pickle=False
)

with (DATA_DIR / "embedding_metadata.json").open("r") as file:
    metadata = json.load(file)

with (DATA_DIR / "chunks.jsonl").open("r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file]

dataset_hash = hashlib.sha256(
    (DATA_DIR / "chunks.jsonl").read_bytes()
).hexdigest()

if dataset_hash != metadata["dataset_hash"]:
    raise ValueError("Chunk dataset has changed")

if [chunk["chunk_id"] for chunk in chunks] != metadata["chunk_ids"]:
    raise ValueError("Chunk IDs do not match")

if embeddings.shape != (len(chunks), 384):
    raise ValueError("Invalid embedding shape")

embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

organizations = np.array([
    chunk["organization"] for chunk in chunks
])

indexes = {
    "all": np.arange(len(chunks))
}

for organization in sorted(set(organizations)):
    indexes[organization.lower()] = np.flatnonzero(
        organizations == organization
    )

for name, ids in indexes.items():

    index = faiss.IndexIDMap2(
        faiss.IndexFlatIP(embeddings.shape[1])
    )

    index.add_with_ids(
        embeddings[ids],
        ids.astype(np.int64)
    )

    faiss.write_index(
        index,
        str(VECTOR_DIR / f"{name}.faiss")
    )

    print(f"{name}: {index.ntotal} vectors saved")

print("Vector database creation completed")