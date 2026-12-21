from sentence_transformers import CrossEncoder
from src.retrieval.hybrid_retriever import HybridRetriever
import numpy as np

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:

    def __init__(self):
        self.retriever = HybridRetriever()

        self.model = CrossEncoder(
            MODEL_NAME,
            device="cpu",
            max_length=512
        )

    def search(self, question, organization="all", top_k=5):

        query = question.lower()

        python_only = (
            organization.lower() == "pytorch"
            and "python" in query
            and "c++" not in query
            and "cpp" not in query
        )

        results = self.retriever.search(
            question,
            organization,
            top_k=48 if python_only else 24
        )

        if python_only:
            results = [
                result for result in results
                if "/docs/cpp/" not in result["source_url"].lower()
            ]

        if not results:
            return []

        pairs = [
            (
                question,
                result["title"] + "\n"
                + result["heading"] + "\n"
                + result["content"]
            )
            for result in results
        ]

        scores = np.asarray(
            self.model.predict(pairs, batch_size=8)
        ).reshape(-1)

        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)

        return sorted(
            results,
            key=lambda result: result["rerank_score"],
            reverse=True
        )[:top_k]


if __name__ == "__main__":

    reranker = Reranker()

    organization = input("Organization: ").strip().lower()
    question = input("Question: ")

    results = reranker.search(
        question,
        organization or "all"
    )

    for result in results:
        print("\nTitle:", result["title"])
        print("Rerank score:", round(result["rerank_score"], 4))
        print("Source:", result["source_url"])
        print("Content:", result["content"][:500])