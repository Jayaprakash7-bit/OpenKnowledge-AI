from pathlib import Path
from collections import defaultdict
from contextlib import closing
from src.retrieval.semantic_retriever import SemanticRetriever
import sqlite3
import hashlib
import re

BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "vector_store" / "keyword_index.db"
DATASET = BASE_DIR / "processed_data" / "chunks.jsonl"


class HybridRetriever:

    def __init__(self):
        self.semantic = SemanticRetriever()
        self.chunks = self.semantic.chunks
        self.build_keyword_index()

    def build_keyword_index(self):

        dataset_hash = hashlib.sha256(DATASET.read_bytes()).hexdigest()

        with closing(sqlite3.connect(DB_PATH)) as conn:

            conn.execute(
                "CREATE TABLE IF NOT EXISTS metadata (dataset_hash TEXT)"
            )

            saved = conn.execute(
                "SELECT dataset_hash FROM metadata"
            ).fetchone()

            if saved and saved[0] == dataset_hash:
                return

            with conn:

                conn.execute("DROP TABLE IF EXISTS chunks")

                conn.execute("""
                    CREATE VIRTUAL TABLE chunks USING fts5(
                        content,
                        title,
                        heading,
                        organization UNINDEXED
                    )
                """)

                conn.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                    [
                        (
                            chunk["content"],
                            chunk["title"],
                            chunk["heading"],
                            chunk["organization"].lower()
                        )
                        for chunk in self.chunks
                    ]
                )

                conn.execute("DELETE FROM metadata")

                conn.execute(
                    "INSERT INTO metadata VALUES (?)",
                    (dataset_hash,)
                )

    def keyword_search(self, question, organization="all", top_k=30):

        words = re.findall(r"[^\W_]+", question.lower())

        if not words:
            return []

        query = " OR ".join(f'"{word}"' for word in set(words))

        sql = "SELECT rowid - 1 FROM chunks WHERE chunks MATCH ?"
        params = [query]

        if organization != "all":
            sql += " AND organization = ?"
            params.append(organization)

        sql += " ORDER BY bm25(chunks, 1.0, 2.0, 1.5, 0.0) LIMIT ?"
        params.append(top_k)

        with closing(sqlite3.connect(DB_PATH)) as conn:
            return [
                row[0] for row in conn.execute(sql, params)
            ]

    def search(self, question, organization="all", top_k=5):

        organization = organization.lower()

        semantic_results = self.semantic.search(
            question, organization, top_k=30
        )

        keyword_results = self.keyword_search(
            question, organization, top_k=30
        )

        scores = defaultdict(float)

        for rank, result in enumerate(semantic_results, 1):
            scores[result["row_id"]] += 1 / (60 + rank)

        for rank, row_id in enumerate(keyword_results, 1):
            scores[row_id] += 1 / (60 + rank)

        ranked = sorted(scores, key=scores.get, reverse=True)

        return [
            {
                **self.chunks[row_id],
                "row_id": row_id,
                "rrf_score": scores[row_id]
            }
            for row_id in ranked[:top_k]
        ]


if __name__ == "__main__":

    retriever = HybridRetriever()

    organization = input("Organization: ").strip().lower()
    question = input("Question: ")

    results = retriever.search(question, organization or "all")

    for result in results:
        print("\nTitle:", result["title"])
        print("Score:", round(result["rrf_score"], 5))
        print("Source:", result["source_url"])
        print("Content:", result["content"][:500])