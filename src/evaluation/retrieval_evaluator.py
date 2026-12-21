import json
from pathlib import Path
from src.retrieval.reranker import Reranker

BASE_DIR = Path(__file__).resolve().parents[2]

TEST_CASES = [
    (
        "python",
        "How do I append an item to a Python list?",
        ["datastructures.html", "stdtypes.html"]
    ),
    (
        "python",
        "How do Python exceptions work?",
        ["errors.html", "exceptions.html"]
    ),
    (
        "fastapi",
        "How do I create my first FastAPI application?",
        ["first-steps"]
    ),
    (
        "fastapi",
        "How does dependency injection work in FastAPI?",
        ["dependencies"]
    ),
    (
        "pytorch",
        "How does automatic differentiation work using Python?",
        ["docs/source/autograd.md", "docs/source/notes/autograd.md"]
    ),
    (
        "pytorch",
        "How do I use an optimizer in PyTorch?",
        ["optim.md"]
    ),
    (
        "scikit-learn",
        "How does Random Forest classification work?",
        ["ensemble.rst", "forest"]
    ),
    (
        "scikit-learn",
        "How do I use cross-validation?",
        ["cross_validation.rst"]
    )
]


def evaluate():

    reranker = Reranker()

    hits = 0
    reciprocal_ranks = []
    report = []

    for organization, question, expected in TEST_CASES:

        results = reranker.search(
            question,
            organization,
            top_k=5
        )

        rank = next(
            (
                i for i, result in enumerate(results, 1)
                if any(
                    path in result["source_url"].lower()
                    for path in expected
                )
            ),
            0
        )

        hits += int(rank > 0)

        reciprocal_ranks.append(
            1 / rank if rank else 0
        )

        report.append({
            "organization": organization,
            "question": question,
            "expected": expected,
            "matched_rank": rank,
            "retrieved_sources": [
                result["source_url"]
                for result in results
            ]
        })

        print(f"\nQuestion: {question}")
        print(f"Organization: {organization}")
        print(f"Matched rank: {rank}")
        print(f"Result: {'PASS' if rank else 'FAIL'}")

    total = len(TEST_CASES)

    hit_rate = hits / total
    mrr = sum(reciprocal_ranks) / total

    print("\nRetrieval Evaluation")
    print(f"Total questions: {total}")
    print(f"Successful retrievals: {hits}")
    print(f"Hit Rate@5: {hit_rate:.2%}")
    print(f"MRR@5: {mrr:.4f}")

    output = BASE_DIR / "processed_data" / "evaluation_results.json"

    output.write_text(
        json.dumps({
            "total_questions": total,
            "hit_rate_at_5": hit_rate,
            "mrr_at_5": mrr,
            "results": report
        }, indent=4),
        encoding="utf-8"
    )

    print(f"Saved to: {output}")


if __name__ == "__main__":
    evaluate()