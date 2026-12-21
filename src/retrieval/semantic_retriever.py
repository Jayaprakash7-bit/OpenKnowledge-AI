from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "processed_data"
VECTOR_DIR = BASE_DIR / "vector_store"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SemanticRetriever:

    def __init__(self):

        with (DATA_DIR / "chunks.jsonl").open("r", encoding="utf-8") as file:
            self.chunks = [json.loads(line) for line in file]

        with (DATA_DIR / "embedding_metadata.json").open("r") as file:
            metadata = json.load(file)

        self.model = SentenceTransformer(
            metadata["model"],
            device="cpu",
            local_files_only=False
        )

        self.indexes = {
            path.stem: faiss.read_index(str(path))
            for path in VECTOR_DIR.glob("*.faiss")
        }

    def search(self, question, organization="all", top_k=5):

        organization = organization.lower()

        if organization not in self.indexes:
            raise ValueError("Invalid organization")

        if not question.strip():
            raise ValueError("Question cannot be empty")

        query_vector = self.model.encode(
            [QUERY_PREFIX + question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)

        index = self.indexes[organization]

        scores, indices = index.search(
            query_vector,
            min(top_k, index.ntotal)
        )

        return [
            {
                **self.chunks[int(index_id)],
                "row_id": int(index_id),
                "score": float(score)
            }
            for score, index_id in zip(scores[0], indices[0])
            if index_id >= 0
        ]


if __name__ == "__main__":

    retriever = SemanticRetriever()

    organization = input("Organization: ").strip().lower()
    question = input("Question: ")

    results = retriever.search(question, organization or "all")

    for result in results:
        print("\nTitle:", result["title"])
        print("Organization:", result["organization"])
        print("Score:", round(result["score"], 4))
        print("Source:", result["source_url"])
        print("Content:", result["content"][:500])